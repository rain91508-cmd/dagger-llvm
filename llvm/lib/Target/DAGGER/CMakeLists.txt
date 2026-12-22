add_llvm_component_group(DAGGER)

set(LLVM_TARGET_DEFINITIONS DAGGER.td)

tablegen(LLVM DAGGERGenInstrInfo.inc -gen-instr-info)
tablegen(LLVM DAGGERGenRegisterInfo.inc -gen-register-info)
tablegen(LLVM DAGGERGenSubtargetInfo.inc -gen-subtarget)

add_public_tablegen_target(DAGGERCommonTableGen)

include_directories(${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR})

add_llvm_component_library(LLVMDAGGERCodeGen
  DAGGER.cpp

  LINK_COMPONENTS
  DAGGERDesc
  DAGGERInfo
  Support

  ADD_TO_COMPONENT
  DAGGER
  )

add_subdirectory(MCTargetDesc)
add_subdirectory(TargetInfo)
add_subdirectory(AsmParser)
add_subdirectory(Disassembler)
