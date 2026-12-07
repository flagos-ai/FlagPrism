// Ascend timeline writer. Source coordinates/actor ownership are supplied by
// the real compiler carrier. This does not certify region bounds or clocks.
#pragma once
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"
#include <cstdint>

namespace flagprism_ascend {
inline constexpr uint64_t kTimelineMagic = UINT64_C(0x46505441314c4f47);
inline constexpr uint64_t kTimelineCommit = UINT64_C(0x46505441434f4d31);
inline constexpr uint64_t kTimelineMaxCount = (UINT64_C(1) << 63) - 1;
inline constexpr uint64_t kTimelineHeaderWords = 8;
inline constexpr uint64_t kTimelineRecordWords = 8;
inline constexpr uint64_t kTimelineActorSlots = 3;
inline constexpr const char *kTimelineClockFile = "__flagprism_sys_cnt_v1__";

// These locations identify the clock instruction, not a user source interval.
// Retain the real lexical/inlining scope while using a private file/line space.
// A missing scope leaves raw collection usable, without a machine-map claim.
inline llvm::DebugLoc timelineClockLocation(llvm::Instruction &source,
                                            uint32_t site, bool exit) {
  if (!site || site > UINT32_C(0x7fffffff))
    llvm::report_fatal_error("Ascend clock marker site exceeds line encoding");
  const auto &original = source.getDebugLoc();
  llvm::DILocalScope *scope =
      original ? original->getScope() : source.getFunction()->getSubprogram();
  if (!scope)
    return {};
  auto &context = source.getContext();
  auto *file = llvm::DIFile::get(context, kTimelineClockFile, "");
  auto *markerScope = llvm::DILexicalBlockFile::get(context, scope, file, 0);
  return llvm::DILocation::get(context, 2 * site - 1 + unsigned(exit), 0,
                               markerScope,
                               original ? original->getInlinedAt() : nullptr);
}

inline llvm::Value *timelineTick(llvm::IRBuilder<> &builder,
                                 const llvm::DebugLoc &location) {
  auto *type = llvm::FunctionType::get(builder.getInt64Ty(), false);
  auto *clock = llvm::InlineAsm::get(type, "MOV $0, SYS_CNT", "=l", true);
  auto *tick = builder.CreateCall(type, clock, {});
  if (location)
    tick->setDebugLoc(location);
  return tick;
}

inline llvm::Value *timelineSelected(llvm::IRBuilder<> &b, llvm::Value *program,
                                     llvm::Value *lastProgram,
                                     llvm::Value *actor) {
  return b.CreateAnd(b.CreateOr(b.CreateICmpEQ(program, b.getInt64(0)),
                                b.CreateICmpEQ(program, lastProgram)),
                     b.CreateICmpULT(actor, b.getInt64(kTimelineActorSlots)));
}

inline llvm::Value *timelineBase(llvm::IRBuilder<> &b, llvm::Value *program,
                                 llvm::Value *actor, uint64_t capacity) {
  if (!capacity || capacity > 16384)
    llvm::report_fatal_error("Ascend timeline pair capacity must be 1..16384");
  // Grid volume one uses only slot zero. Addressing is in actual i64 words;
  // both header and each pair occupy one independent 64-byte cache line.
  auto *slot = b.CreateSelect(b.CreateICmpEQ(program, b.getInt64(0)),
                              b.getInt64(0), b.getInt64(1));
  return b.CreateMul(
      b.CreateAdd(b.CreateMul(slot, b.getInt64(kTimelineActorSlots)), actor),
      b.getInt64(kTimelineHeaderWords + capacity * kTimelineRecordWords));
}

inline llvm::LoadInst *timelineLoad(llvm::IRBuilder<> &b, llvm::Value *pointer,
                                    llvm::Value *word) {
  auto *value =
      b.CreateLoad(b.getInt64Ty(), b.CreateGEP(b.getInt64Ty(), pointer, word));
  value->setVolatile(true);
  return value;
}

inline void timelineStore(llvm::IRBuilder<> &b, llvm::Value *pointer,
                          llvm::Value *word, llvm::Value *value) {
  auto *store =
      b.CreateStore(value, b.CreateGEP(b.getInt64Ty(), pointer, word));
  store->setVolatile(true);
}

// Optional, proved-single-writer bookkeeping. Each actual runtime program slot
// has independent scalar state; it never shares a cursor with the other slot.
// Only the common plan consumer can construct this context after proving the
// source-coordinate/actor domain. Ordinary legacy callers retain global state.
struct TimelinePrivateState {
  enum Field { Cursor, Attempt, Dropped, Flags };
  llvm::AllocaInst *values[4][2];
  llvm::SmallVector<llvm::AllocaInst *, 8> promotable;
  explicit TimelinePrivateState(llvm::Function &function) {
    llvm::IRBuilder<> b(&*function.getEntryBlock().getFirstInsertionPt());
    for (unsigned field = 0; field < 4; ++field)
      for (unsigned slot = 0; slot < 2; ++slot) {
        auto *value =
            b.CreateAlloca(b.getInt64Ty(), nullptr, "timeline.private");
        b.CreateStore(b.getInt64(0), value);
        values[field][slot] = value;
        promotable.push_back(value);
      }
  }
  llvm::Value *get(llvm::IRBuilder<> &b, Field field, llvm::Value *program) {
    return b.CreateSelect(b.CreateICmpEQ(program, b.getInt64(0)),
                          b.CreateLoad(b.getInt64Ty(), values[field][0]),
                          b.CreateLoad(b.getInt64Ty(), values[field][1]));
  }
  void set(llvm::IRBuilder<> &b, Field field, llvm::Value *program,
           llvm::Value *value) {
    auto *first = b.CreateICmpEQ(program, b.getInt64(0));
    auto *zero = b.CreateLoad(b.getInt64Ty(), values[field][0]);
    auto *last = b.CreateLoad(b.getInt64Ty(), values[field][1]);
    b.CreateStore(b.CreateSelect(first, value, zero), values[field][0]);
    b.CreateStore(b.CreateSelect(first, last, value), values[field][1]);
  }
  void finish(llvm::Function &function, llvm::Value *pointer,
              llvm::Value *actor, uint64_t capacity) {
    llvm::SmallVector<llvm::ReturnInst *, 4> exits;
    for (llvm::BasicBlock &block : function)
      if (auto *ret = llvm::dyn_cast<llvm::ReturnInst>(block.getTerminator()))
        exits.push_back(ret);
    for (auto *ret : exits)
      for (unsigned slot = 0; slot < 2; ++slot) {
        llvm::IRBuilder<> b(ret);
        auto *flags = b.CreateLoad(b.getInt64Ty(), values[Flags][slot]);
        auto *thenTerminator = llvm::SplitBlockAndInsertIfThen(
            b.CreateICmpNE(b.CreateAnd(flags, b.getInt64(1)), b.getInt64(0)),
            ret, false);
        llvm::IRBuilder<> publish(thenTerminator);
        auto *base = publish.CreateMul(
            publish.CreateAdd(actor,
                              publish.getInt64(slot * kTimelineActorSlots)),
            publish.getInt64(kTimelineHeaderWords +
                             capacity * kTimelineRecordWords));
        for (auto field : {Attempt, Dropped, Flags, Cursor}) {
          const unsigned word = field == Cursor    ? 1
                                : field == Attempt ? 2
                                : field == Dropped ? 3
                                                   : 7;
          timelineStore(
              publish, pointer, publish.CreateAdd(base, publish.getInt64(word)),
              publish.CreateLoad(publish.getInt64Ty(), values[field][slot]));
        }
      }
    llvm::DominatorTree dominance(function);
    llvm::PromoteMemToReg(promotable, dominance);
  }
};

inline llvm::Value *beginTimeline(llvm::Instruction *position,
                                  llvm::Value *pointer, llvm::Value *program,
                                  llvm::Value *lastProgram, llvm::Value *actor,
                                  llvm::Value *physicalBlock,
                                  llvm::Value *actorCount, uint64_t capacity,
                                  const llvm::DebugLoc &clockLocation,
                                  TimelinePrivateState *state = nullptr) {
  llvm::IRBuilder<> b(position);
  auto *selected = timelineSelected(b, program, lastProgram, actor);
  auto *head = position->getParent();
  auto *thenTerminator =
      llvm::SplitBlockAndInsertIfThen(selected, position, false);
  llvm::IRBuilder<> selectedBuilder(thenTerminator);
  auto *base = timelineBase(selectedBuilder, program, actor, capacity);
  auto word = [&](uint64_t offset) {
    return selectedBuilder.CreateAdd(base, selectedBuilder.getInt64(offset));
  };
  llvm::Value *flags =
      state ? state->get(selectedBuilder, TimelinePrivateState::Flags, program)
            : timelineLoad(selectedBuilder, pointer, word(7));
  auto *initialized = selectedBuilder.CreateOr(
      flags,
      selectedBuilder.CreateOr(
          selectedBuilder.getInt64(1),
          selectedBuilder.CreateShl(actorCount, selectedBuilder.getInt64(8))));
  llvm::Instruction *initTerminator = thenTerminator;
  if (state)
    initTerminator = llvm::SplitBlockAndInsertIfThen(
        selectedBuilder.CreateICmpEQ(
            selectedBuilder.CreateAnd(flags, selectedBuilder.getInt64(1)),
            selectedBuilder.getInt64(0)),
        thenTerminator, false);
  llvm::IRBuilder<> initialize(initTerminator);
  auto initWord = [&](uint64_t offset) {
    return initialize.CreateAdd(base, initialize.getInt64(offset));
  };
  timelineStore(initialize, pointer, initWord(4), program);
  timelineStore(initialize, pointer, initWord(5), actor);
  timelineStore(initialize, pointer, initWord(6), physicalBlock);
  timelineStore(initialize, pointer, initWord(7), initialized);
  timelineStore(initialize, pointer, initWord(0),
                initialize.getInt64(kTimelineMagic));
  selectedBuilder.SetInsertPoint(thenTerminator);
  if (state)
    state->set(selectedBuilder, TimelinePrivateState::Flags, program,
               initialized);
  auto *tick = timelineTick(selectedBuilder, clockLocation);
  auto *tail = position->getParent();
  auto *phi = llvm::PHINode::Create(b.getInt64Ty(), 2, "timeline.start",
                                    &*tail->begin());
  phi->addIncoming(b.getInt64(0), head);
  phi->addIncoming(tick, thenTerminator->getParent());
  return phi;
}

inline void endTimeline(llvm::Instruction *position, llvm::Value *pointer,
                        llvm::Value *program, llvm::Value *lastProgram,
                        llvm::Value *actor, llvm::Value *physicalBlock,
                        llvm::Value *start, uint64_t capacity, uint32_t site,
                        uint32_t semantic, const llvm::DebugLoc &clockLocation,
                        llvm::Value *checkpointTick = nullptr,
                        TimelinePrivateState *state = nullptr) {
  llvm::IRBuilder<> b(position);
  auto *selected = timelineSelected(b, program, lastProgram, actor);
  auto *selectedTerminator =
      llvm::SplitBlockAndInsertIfThen(selected, position, false);
  llvm::IRBuilder<> s(selectedTerminator);
  auto *end = checkpointTick ? checkpointTick : timelineTick(s, clockLocation);
  auto *base = timelineBase(s, program, actor, capacity);
  auto word = [&](uint64_t offset) {
    return s.CreateAdd(base, s.getInt64(offset));
  };
  llvm::Value *attempt =
      state ? state->get(s, TimelinePrivateState::Attempt, program)
            : timelineLoad(s, pointer, word(2));
  auto *saturated = s.CreateICmpEQ(attempt, s.getInt64(kTimelineMaxCount));
  auto *nextAttempt =
      s.CreateSelect(saturated, attempt, s.CreateAdd(attempt, s.getInt64(1)));
  if (state)
    state->set(s, TimelinePrivateState::Attempt, program, nextAttempt);
  else
    timelineStore(s, pointer, word(2), nextAttempt);
  llvm::Value *flags = state
                           ? state->get(s, TimelinePrivateState::Flags, program)
                           : timelineLoad(s, pointer, word(7));
  auto *nextFlags = s.CreateOr(
      flags, s.CreateSelect(saturated, s.getInt64(2), s.getInt64(0)));
  if (state)
    state->set(s, TimelinePrivateState::Flags, program, nextFlags);
  else
    timelineStore(s, pointer, word(7), nextFlags);
  llvm::Value *cursor =
      state ? state->get(s, TimelinePrivateState::Cursor, program)
            : timelineLoad(s, pointer, word(1));
  llvm::Instruction *successTerminator = nullptr, *dropTerminator = nullptr;
  llvm::SplitBlockAndInsertIfThenElse(
      s.CreateICmpULT(cursor, s.getInt64(capacity)), selectedTerminator,
      &successTerminator, &dropTerminator);
  llvm::IRBuilder<> success(successTerminator);
  auto *offset = success.CreateAdd(
      base,
      success.CreateAdd(
          success.getInt64(kTimelineHeaderWords),
          success.CreateMul(cursor, success.getInt64(kTimelineRecordWords))));
  const uint64_t descriptor = site | (uint64_t(semantic) << 32);
  auto *tag = success.CreateXor(success.getInt64(kTimelineCommit ^ descriptor),
                                attempt);
  tag = success.CreateXor(tag, program);
  tag = success.CreateXor(tag, actor);
  tag = success.CreateXor(tag, physicalBlock);
  llvm::Value *values[] = {success.getInt64(descriptor),
                           attempt,
                           start,
                           end,
                           program,
                           actor,
                           physicalBlock,
                           tag};
  for (uint64_t index = 0; index < kTimelineRecordWords; ++index)
    timelineStore(success, pointer,
                  success.CreateAdd(offset, success.getInt64(index)),
                  values[index]);
  // Readers wait for actual kernel/transfer completion; no new device barrier
  // or cross-actor shared header is inserted by this writer.
  auto *nextCursor = success.CreateAdd(cursor, success.getInt64(1));
  if (state)
    state->set(success, TimelinePrivateState::Cursor, program, nextCursor);
  else
    timelineStore(success, pointer,
                  success.CreateAdd(base, success.getInt64(1)), nextCursor);
  llvm::IRBuilder<> drop(dropTerminator);
  auto *dropAddress = drop.CreateAdd(base, drop.getInt64(3));
  llvm::Value *oldDrop =
      state ? state->get(drop, TimelinePrivateState::Dropped, program)
            : timelineLoad(drop, pointer, dropAddress);
  auto *nextDrop = drop.CreateSelect(
      drop.CreateICmpEQ(oldDrop, drop.getInt64(kTimelineMaxCount)), oldDrop,
      drop.CreateAdd(oldDrop, drop.getInt64(1)));
  if (state)
    state->set(drop, TimelinePrivateState::Dropped, program, nextDrop);
  else
    timelineStore(drop, pointer, dropAddress, nextDrop);
  llvm::Value *oldFlags =
      state
          ? state->get(drop, TimelinePrivateState::Flags, program)
          : timelineLoad(drop, pointer, drop.CreateAdd(base, drop.getInt64(7)));
  auto *droppedFlags = drop.CreateOr(oldFlags, drop.getInt64(4));
  if (state)
    state->set(drop, TimelinePrivateState::Flags, program, droppedFlags);
  else
    timelineStore(drop, pointer, drop.CreateAdd(base, drop.getInt64(7)),
                  droppedFlags);
}
} // namespace flagprism_ascend
