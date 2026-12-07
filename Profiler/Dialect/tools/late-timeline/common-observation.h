// Shared observation contract projection for actual optimized NVPTX LLVM.
// Included after Site and classify declarations; no device-specific level
// policy.
static json::Value retainedJSON(StringRef text) {
  auto parsed = json::parse(text);
  if (!parsed)
    report_fatal_error(Twine(toString(parsed.takeError())));
  return std::move(*parsed);
}
static json::Value sourcePosition(const DILocation *loc);
static bool sameSourceScope(const Instruction *a, const Instruction *b) {
  auto x = sourcePosition(a->getDebugLoc().get());
  auto y = sourcePosition(b->getDebugLoc().get());
  if (!x.getAsObject() || !y.getAsObject())
    return false;
  // Exactly the public source key: normalized file, line and full inline chain.
  // Native columns remain navigation, not separate top-level source scopes.
  x.getAsObject()->erase("column");
  y.getAsObject()->erase("column");
  return x == y;
}
static bool singleSourceSpan(const Site &site) {
  return llvm::all_of(site.origins, [&](const Instruction *member) {
    return sameSourceScope(site.call, member);
  });
}
static std::string nativeRole(StringRef kind) {
  if (kind.contains("load"))
    return "memory_read";
  if (kind.contains("store"))
    return "memory_write";
  if (kind.contains("atomic"))
    return "atomic";
  if (kind.contains("matrix"))
    return "matrix";
  if (kind == "compute_issue_bracket")
    return "compute";
  if (kind == "bookkeeping_issue_bracket")
    return "bookkeeping";
  if (kind == "copy_submit_after" || kind == "commit_after" ||
      kind == "tma_copy_issue_bracket" || kind == "bulk_commit_issue_bracket")
    return "submit";
  if (kind.contains("wait"))
    return "wait";
  if (kind.contains("barrier") || kind.contains("sync"))
    return "sync";
  if (kind == "control_checkpoint")
    return "control";
  return "unknown";
}
// Refine semantic facts without changing legacy native site boundaries.
// Warp collectives and predicated shared accesses can have side effects in
// LLVM's model while still exposing an exact, known execution role.
static std::string nativeRole(const Site &site) {
  std::string role = nativeRole(site.kind);
  if (role != "unknown")
    return role;
  std::string common;
  for (Instruction *member : site.origins) {
    auto *call = dyn_cast<CallBase>(member);
    if (!call)
      return "unknown";
    std::string actual;
    if (auto *function = call->getCalledFunction()) {
      if (function->getName().starts_with("llvm.nvvm.shfl.sync."))
        actual = "compute";
    } else if (auto *assembly = dyn_cast<InlineAsm>(call->getCalledOperand())) {
      StringRef text = assembly->getAsmString();
      if (text == "@$2 st.shared.b32 [ $0 + 0 ], $1;")
        actual = "memory_write";
      if (text == "@$2 ld.shared.b32 $0, [ $1 + 0 ];")
        actual = "memory_read";
    }
    if (actual.empty() || (!common.empty() && common != actual))
      return "unknown";
    common = actual;
  }
  return common.empty() ? "unknown" : common;
}
static json::Value sourcePosition(const DILocation *loc) {
  if (!loc || !loc->getLine() || loc->getFilename().empty())
    return nullptr;
  auto position = [](const DILocation *where) {
    std::string file = where->getFilename().str();
    if (!sys::path::is_absolute(file) && !where->getDirectory().empty())
      file = where->getDirectory().str() + "/" + file;
    return json::Object{{"file", file},
                        {"line", where->getLine()},
                        {"column", where->getColumn()}};
  };
  json::Object source = position(loc);
  json::Array chain;
  for (const DILocation *caller = loc->getInlinedAt(); caller;
       caller = caller->getInlinedAt())
    chain.push_back(position(caller));
  source["inline_chain"] = std::move(chain);
  return json::Value(std::move(source));
}
static json::Object observationInventory(Function &function,
                                         ArrayRef<Site> sites,
                                         StringRef ordinary) {
  DenseMap<Instruction *, unsigned> ids;
  DenseMap<BasicBlock *, unsigned> blocks;
  unsigned next = 0, blockID = 0;
  for (BasicBlock &block : function) {
    blocks[&block] = ++blockID;
    for (Instruction &instruction : block)
      ids[&instruction] = ++next;
  }
  json::Array operations, cfg, available;
  for (BasicBlock &block : function) {
    json::Array successorsJSON;
    for (BasicBlock *successor : successors(&block))
      successorsJSON.push_back(blocks[successor]);
    cfg.push_back(json::Object{{"id", blocks[&block]},
                               {"successors", std::move(successorsJSON)}});
    for (Instruction &instruction : block) {
      json::Array operands;
      for (Value *operand : instruction.operands())
        if (auto *definition = dyn_cast<Instruction>(operand))
          if (ids.count(definition))
            operands.push_back(ids[definition]);
      std::string primitive = instruction.getOpcodeName();
      if (auto *call = dyn_cast<CallBase>(&instruction)) {
        if (auto *callee = call->getCalledFunction())
          primitive = callee->getName().str();
        else if (auto *assembly = dyn_cast<InlineAsm>(call->getCalledOperand()))
          primitive = assembly->getAsmString();
      }
      operations.push_back(json::Object{
          {"id", ids[&instruction]},
          {"order", ids[&instruction]},
          {"block", "bb:" + std::to_string(blocks[&block])},
          {"native_primitive", primitive},
          {"native_kind", classify(instruction)},
          {"operand_instruction_ids", std::move(operands)},
          {"source", sourcePosition(instruction.getDebugLoc().get())}});
    }
  }
  for (const Site &site : sites) {
    json::Array members, fields;
    for (Instruction *member : site.origins)
      members.push_back(ids[member]);
    if (site.payload)
      fields.push_back(
          json::Object{{"name", "native_payload"},
                       {"type", "u64"},
                       {"native_binding", "existing_nvidia_payload_v1"}});
    std::string before = "llvm:" + std::to_string(ids[site.call]) + ":before";
    std::string after =
        "llvm:" + std::to_string(ids[site.last]) +
        (site.kind == "control_checkpoint" ? ":before" : ":after");
    std::string semantics = measuresWait(site) ? "wait_bracket"
                            : site.interval    ? "issue"
                            : site.kind == "control_checkpoint"
                                ? "control_checkpoint"
                                : "operation_checkpoint";
    available.push_back(json::Object{
        {"id", site.id},
        {"order", ids[site.call]},
        {"end_order", ids[site.last]},
        {"block", "bb:" + std::to_string(blocks[site.call->getParent()])},
        {"control_path", json::Array{}},
        {"subject", "kernel-thread"},
        {"kind", "native"},
        {"role", nativeRole(site)},
        {"semantics", semantics},
        {"begin_anchor",
         site.interval ? json::Value(before) : json::Value(nullptr)},
        {"end_anchor", after},
        {"parents", json::Array{}},
        {"source", sourcePosition(site.call->getDebugLoc().get())},
        {"payload_fields", std::move(fields)},
        {"native_kind", site.kind},
        {"single_source_native_span", singleSourceSpan(site)},
        {"instruction_ids", std::move(members)},
        {"native_member_count", site.members},
        {"access_bytes", site.storeBytes}});
  }
  auto hash = SHA256::hash(ArrayRef<uint8_t>(
      reinterpret_cast<const uint8_t *>(ordinary.data()), ordinary.size()));
  return json::Object{
      {"schema_version", 1},
      {"backend", "nvidia"},
      {"input_sha256", toHex(hash, true)},
      {"kernel", function.getName()},
      {"control_model", "llvm_cfg_blocks_no_fabricated_scf_ancestry"},
      {"capabilities", json::Object{{"same_source_issue_span_v1", true}}},
      {"sites", std::move(available)},
      {"operations", std::move(operations)},
      {"blocks", std::move(cfg)}};
}
