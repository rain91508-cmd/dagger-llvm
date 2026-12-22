add_llvm_component_library(LLVMDAGGERDisassembler
  DAGGERDisassembler.cpp

  LINK_COMPONENTS
  MCDisassembler
  MC
  DAGGERDesc
  DAGGERInfo
  Support

  ADD_TO_COMPONENT
  DAGGER
  )
