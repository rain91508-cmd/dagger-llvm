add_llvm_component_library(LLVMDAGGERInfo
  DAGGERTargetInfo.cpp

  LINK_COMPONENTS
  MC
  Support

  ADD_TO_COMPONENT
  DAGGER
  )
