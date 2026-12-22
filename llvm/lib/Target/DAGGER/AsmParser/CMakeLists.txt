add_llvm_component_library(LLVMDAGGERAsmParser
  DAGGERAsmParser.cpp

  LINK_COMPONENTS
  MC
  MCParser
  DAGGERDesc
  DAGGERInfo
  Support

  ADD_TO_COMPONENT
  DAGGER
  )
