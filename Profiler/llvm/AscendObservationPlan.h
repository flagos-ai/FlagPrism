// One physical recorder for any common observation plan; no detail-level
// policy.
#pragma once
#include "AscendTimeline.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include <memory>

namespace flagprism_ascend {
using OriginalInstructions =
    llvm::SmallVector<llvm::SmallVector<llvm::Instruction *, 32>, 8>;

inline bool canonicalEntryCoordinates(llvm::CallInst &carrier) {
  using namespace llvm;
  auto unextend = [](Value *value) -> Value * {
    auto *cast = dyn_cast<SExtInst>(value);
    return cast && cast->getSrcTy()->isIntegerTy(32) &&
                   cast->getDestTy()->isIntegerTy(64)
               ? cast->getOperand(0)
               : nullptr;
  };
  Value *x = unextend(carrier.getArgOperand(0)),
        *y = unextend(carrier.getArgOperand(1)),
        *z = unextend(carrier.getArgOperand(2)),
        *gx = unextend(carrier.getArgOperand(3)),
        *gy = unextend(carrier.getArgOperand(4)),
        *gz = unextend(carrier.getArgOperand(5));
  if (!x || !y || !z || !gx || !gy || !gz)
    return false;
  auto binary = [](Value *value, unsigned opcode,
                   Value *right) -> BinaryOperator * {
    auto *result = dyn_cast<BinaryOperator>(value);
    return result && result->getOpcode() == opcode &&
                   result->getOperand(1) == right
               ? result
               : nullptr;
  };
  auto *zr = binary(z, Instruction::SRem, gz),
       *yr = binary(y, Instruction::SRem, gy),
       *xr = binary(x, Instruction::SRem, gx);
  if (!zr || !yr || !xr)
    return false;
  Value *block = zr->getOperand(0);
  auto *trunc = dyn_cast<TruncInst>(block);
  auto *call = trunc ? dyn_cast<CallInst>(trunc->getOperand(0)) : nullptr;
  if (!trunc || !trunc->getType()->isIntegerTy(32) || !call ||
      !call->getCalledFunction() ||
      call->getCalledFunction()->getName() != "llvm.hivm.GET.BLOCK.IDX")
    return false;
  auto *yd = binary(yr->getOperand(0), Instruction::SDiv, gz);
  auto *xd = dyn_cast<BinaryOperator>(xr->getOperand(0));
  auto *product = xd && xd->getOpcode() == Instruction::SDiv
                      ? dyn_cast<BinaryOperator>(xd->getOperand(1))
                      : nullptr;
  if (!yd || yd->getOperand(0) != block || !xd || xd->getOperand(0) != block ||
      !product || product->getOpcode() != Instruction::Mul)
    return false;
  return (product->getOperand(0) == gy && product->getOperand(1) == gz) ||
         (product->getOperand(0) == gz && product->getOperand(1) == gy);
}

inline bool emitObservationPlan(llvm::Function &function, llvm::StringRef path,
                                const OriginalInstructions &original,
                                llvm::Value *pointer, llvm::Value *actor,
                                llvm::Value *physicalBlock,
                                llvm::Value *actorCount, uint64_t capacity,
                                llvm::json::Array &sites,
                                llvm::json::Object &operationPlan) {
  using namespace llvm;
  auto buffer = MemoryBuffer::getFile(path);
  if (!buffer)
    report_fatal_error("Cannot read common observation lowering envelope");
  auto parsed = json::parse((*buffer)->getBuffer());
  auto *envelope = parsed ? parsed->getAsObject() : nullptr;
  auto *inventory = envelope ? envelope->getObject("inventory") : nullptr;
  auto *plan = envelope ? envelope->getObject("plan") : nullptr;
  if (!inventory || !plan)
    report_fatal_error("Malformed common observation envelope");
  auto input =
      MemoryBuffer::getFile(function.getParent()->getModuleIdentifier());
  if (!input)
    report_fatal_error(
        "Missing exact actor input for observation plan binding");
  auto inputHash =
      toHex(SHA256::hash(arrayRefFromStringRef((*input)->getBuffer())), true);
  if (inventory->getString("input_sha256") != StringRef(inputHash) ||
      plan->getString("input_sha256") != StringRef(inputHash))
    report_fatal_error(
        "Common observation plan belongs to a different actor input");
  auto *anchors = inventory->getObject("anchor_table");
  auto *carriers = inventory->getObject("coordinate_carriers");
  auto *rows = inventory->getArray("sites");
  auto *events = plan->getArray("events");
  auto *contract = plan->getObject("record_contract");
  auto *core = contract ? contract->getArray("core_fields") : nullptr;
  const char *required[] = {"event_id",     "sequence",
                            "ticks",        "observer_identity",
                            "clock_domain", "completeness"};
  if (!anchors || !carriers || !rows || !events || !core || core->size() != 6)
    report_fatal_error(
        "Common observation plan lacks anchors or recorder contract");
  for (unsigned n = 0; n < 6; ++n)
    if ((*core)[n].getAsString() != StringRef(required[n]))
      report_fatal_error("Common observation plan loses core recorder fields");
  DenseMap<int64_t, const json::Object *> indexed;
  for (const auto &row : *rows) {
    auto *site = row.getAsObject();
    auto id = site ? site->getInteger("id") : llvm::None;
    if (!id || indexed.count(*id))
      report_fatal_error("Invalid inventory site identity");
    indexed[*id] = site;
  }
  auto resolve = [&](StringRef key) -> Instruction * {
    auto *anchor = anchors->getObject(key);
    auto block = anchor ? anchor->getInteger("block_ordinal") : llvm::None;
    auto instruction =
        anchor ? anchor->getInteger("instruction_ordinal") : llvm::None;
    if (!anchor || anchor->getString("function") != function.getName() ||
        anchor->getString("position") != StringRef("before") || !block ||
        !instruction || *block < 0 || *instruction < 0 ||
        uint64_t(*block) >= original.size() ||
        uint64_t(*instruction) >= original[*block].size())
      report_fatal_error(
          "Common observation anchor is not an original instruction");
    auto *result = original[*block][*instruction];
    if (isa<PHINode>(result))
      report_fatal_error("Cannot record before an LLVM PHI");
    return result;
  };
  // Validate and retain every original pointer before the first CFG mutation.
  struct Event {
    Instruction *begin;
    Instruction *end;
    CallInst *carrier;
    uint32_t id;
    const json::Object *description;
    const json::Object *binding;
    std::string body;
    std::string block;
  };
  SmallVector<Event, 32> selected;
  DominatorTree dominance(function);
  for (const auto &value : *events) {
    const auto *event = value.getAsObject();
    auto id = event ? event->getInteger("event_id") : llvm::None;
    auto *members = event ? event->getArray("members") : nullptr;
    auto begin = event ? event->getString("begin_anchor") : llvm::None;
    auto end = event ? event->getString("end_anchor") : llvm::None;
    if (!id || *id <= 0 || *id > INT32_MAX || !members || members->empty() ||
        !begin)
      report_fatal_error("Unsupported common observation event or endpoint");
    const auto member = (*members)[0].getAsInteger();
    auto *row = member ? indexed.lookup(*member) : nullptr;
    auto *native = row ? row->getObject("ascend") : nullptr;
    auto carrierID = native ? native->getInteger("available_coordinate_carrier")
                            : llvm::None;
    auto *binding =
        carrierID ? carriers->getObject(std::to_string(*carrierID)) : nullptr;
    auto carrierAnchor = binding ? binding->getString("anchor") : llvm::None;
    auto *carrier =
        carrierAnchor ? dyn_cast<CallInst>(resolve(*carrierAnchor)) : nullptr;
    auto *payload = event->getArray("payload_fields");
    if (!carrier || carrier->arg_size() != 6 || !payload || !payload->empty())
      report_fatal_error(
          "Common event requests unavailable Ascend coordinates or payload");
    Instruction *first = resolve(*begin), *last = end ? resolve(*end) : first;
    if (first->getParent() != last->getParent())
      report_fatal_error(
          "Ascend inventory has no cross-block source exit proof");
    for (Value *argument : carrier->args()) {
      if (!argument->getType()->isIntegerTy(64))
        report_fatal_error("Common event coordinates are not six i64 values");
      if (auto *definition = dyn_cast<Instruction>(argument))
        if (definition == first || !dominance.dominates(definition, first))
          report_fatal_error(
              "Common event coordinates are unavailable at its begin anchor");
    }
    if (first != last && !first->comesBefore(last))
      report_fatal_error("Common event end precedes its begin anchor");
    std::string body, block;
    raw_string_ostream bodyStream(body), blockStream(block);
    first->getParent()->printAsOperand(blockStream, false);
    for (Instruction *at = first; at && (at != last || first == last);
         at = at->getNextNode()) {
      at->print(bodyStream);
      bodyStream << "\n";
      if (at == last)
        break;
    }
    bodyStream.flush();
    blockStream.flush();
    selected.push_back({first, last, carrier, uint32_t(*id), event, binding,
                        std::move(body), std::move(block)});
  }
  // This is a recorder capability proof, shared by both plans. The admitted
  // runtime bounds the logical grid to INT32_MAX. The exact SDK div/rem tuple
  // is then bijective over that grid; subactor identity is supplied once by
  // the fixed cube/vector ABI. Rotating/unknown tuples use the original writer.
  bool privateEligible = !selected.empty() && !function.hasPersonalityFn();
  std::string privateReason =
      "canonical_entry_tuple_single_writer_normal_returns";
  CallInst *firstCarrier =
      selected.empty() ? nullptr : selected.front().carrier;
  if (privateEligible)
    privateEligible = firstCarrier->getParent() == &function.getEntryBlock() &&
                      canonicalEntryCoordinates(*firstCarrier);
  for (const auto &event : selected)
    for (unsigned coordinate = 0; coordinate < 6; ++coordinate) {
      auto *value = event.carrier->getArgOperand(coordinate);
      if (value != firstCarrier->getArgOperand(coordinate))
        privateEligible = false;
      if (auto *definition = dyn_cast<Instruction>(value))
        if (definition->getParent() != &function.getEntryBlock())
          privateEligible = false;
    }
  unsigned returnCount = 0;
  for (const auto &block : original)
    for (Instruction *instruction : block) {
      if (instruction->isTerminator() && !isa<BranchInst>(instruction) &&
          !isa<SwitchInst>(instruction) && !isa<ReturnInst>(instruction))
        privateEligible = false;
      returnCount += isa<ReturnInst>(instruction);
      if (auto *call = dyn_cast<CallBase>(instruction)) {
        if (call->doesNotReturn())
          privateEligible = false;
        if (auto *direct = dyn_cast<CallInst>(call))
          if (direct->isMustTailCall())
            privateEligible = false;
        if (auto *assembly = dyn_cast<InlineAsm>(call->getCalledOperand())) {
          if (!StringRef(assembly->getAsmString())
                   .startswith("/* flagprism.source_census_site.v3:"))
            privateEligible = false;
        } else if (!call->getCalledFunction())
          privateEligible = false;
      }
    }
  privateEligible &= returnCount != 0;
  if (!privateEligible)
    privateReason =
        "unproved_coordinate_or_normal_exit_domain_original_global_writer";
  std::unique_ptr<TimelinePrivateState> privateState;
  if (privateEligible)
    privateState = std::make_unique<TimelinePrivateState>(function);
  for (const auto &event : selected) {
    IRBuilder<> b(event.begin);
    auto *carrier = event.carrier;
    Value *program = b.CreateAdd(
        carrier->getArgOperand(0),
        b.CreateMul(carrier->getArgOperand(3),
                    b.CreateAdd(carrier->getArgOperand(1),
                                b.CreateMul(carrier->getArgOperand(4),
                                            carrier->getArgOperand(2)))));
    Value *last =
        b.CreateSub(b.CreateMul(carrier->getArgOperand(3),
                                b.CreateMul(carrier->getArgOperand(4),
                                            carrier->getArgOperand(5))),
                    b.getInt64(1));
    const DebugLoc entry = timelineClockLocation(*event.begin, event.id, false);
    const DebugLoc exit = timelineClockLocation(*event.end, event.id, true);
    Value *start =
        beginTimeline(event.begin, pointer, program, last, actor, physicalBlock,
                      actorCount, capacity, entry, privateState.get());
    const bool checkpoint = !event.description->getString("end_anchor");
    endTimeline(event.end, pointer, program, last, actor, physicalBlock, start,
                capacity, event.id, 1, exit, checkpoint ? start : nullptr,
                privateState.get());
    json::Object site{
        {"site_id", event.id},
        {"semantic_code", 1},
        {"operation_class", "common_planned_native_region"},
        {"public_semantic", "source_control_interval"},
        {"boundary_status", "unverified"},
        {"scope", "common_plan_original_llvm_anchors"},
        {"original_block", event.block},
        {"original_instructions", event.body},
        {"original_instructions_sha256",
         toHex(SHA256::hash(arrayRefFromStringRef(event.body)), true)},
        {"timing_semantics", *event.description->getString("semantics")},
        {"role", *event.description->getString("role")},
        {"subject", *event.description->getString("subject")},
        {"source_op_id", *event.binding->getInteger("source_op_id")},
        {"frontend_column", *event.binding->getInteger("column")},
        {"clock_marker",
         json::Object{
             {"version", 1},
             {"file", kTimelineClockFile},
             {"entry_line", entry ? int64_t(entry.getLine()) : 0},
             {"exit_line", !checkpoint && exit ? int64_t(exit.getLine()) : 0},
             {"status", entry && (checkpoint || exit)
                            ? "debug_locations_emitted"
                            : "missing_debug_scope"}}}};
    json::Array members;
    for (const auto &member : *event.description->getArray("members"))
      members.push_back(*member.getAsInteger());
    site["inventory_members"] = std::move(members);
    sites.push_back(std::move(site));
  }
  if (privateState)
    privateState->finish(function, pointer, actor, capacity);
  operationPlan["recorder_state"] =
      json::Object{{"kind", privateEligible ? "private_ssa_two_program_slots_v1"
                                            : "original_global_state"},
                   {"proof", privateReason},
                   {"program_slot_states", 2},
                   {"publication",
                    privateEligible ? "real_returns_only_arrived_slots"
                                    : "original_global_per_record_publication"},
                   {"record_bytes", 64}};
  operationPlan["policy"] = "shared_observation_plan";
  operationPlan["plan_sha256"] = *plan->getString("plan_sha256");
  operationPlan["inventory_sha256"] = *plan->getString("inventory_sha256");
  operationPlan["selected_count"] = int64_t(selected.size());
  operationPlan["lowering_envelope_sha256"] =
      toHex(SHA256::hash(arrayRefFromStringRef((*buffer)->getBuffer())), true);
  operationPlan["common_observation"] = std::move(*parsed);
  return true;
}
} // namespace flagprism_ascend
