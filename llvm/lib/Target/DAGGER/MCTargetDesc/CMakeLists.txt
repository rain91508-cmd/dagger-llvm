add_llvm_component_library(LLVMDAGGERDesc
  DAGGERAsmBackend.cpp
  DAGGERELFObjectWriter.cpp
  DAGGERInstPrinter.cpp
  DAGGERMCAsmInfo.cpp
  DAGGERMCCodeEmitter.cpp
  DAGGERMCTargetDesc.cpp

  LINK_COMPONENTS
  MC
  DAGGERInfo
  Support

  ADD_TO_COMPONENT
  DAGGER
  )
