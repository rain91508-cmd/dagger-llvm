//===-- DAGGERExpConfig.cpp - experimental encoding config -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DAGGERExpConfig.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace llvm::dagger;

static cl::opt<bool> ExpEnable(
    "dagger-exp", cl::init(false),
    cl::desc("DAGGER experimental 128-bit encoding emission "
             "(endpoint limits unless -dagger-exp-limits overrides)"));
static cl::opt<std::string> ExpLimitsOpt(
    "dagger-exp-limits", cl::init(""),
    cl::desc("DAGGER experimental limit overrides, Sail "
             "DAGGER_EXP_LIMITS syntax (lanes=8,hands=32,...); "
             "parsed but inert without -dagger-exp or a preset"));
enum ExpPresetKind { ExpPresetNone, ExpPresetEndpoint, ExpPresetCurrent };
static cl::opt<ExpPresetKind> ExpPreset(
    "dagger-exp-preset", cl::init(ExpPresetNone),
    cl::desc("DAGGER experimental encoding preset (enables the mode)"),
    cl::values(clEnumValN(ExpPresetEndpoint, "endpoint",
                          "all limits at maxima, remotewrite off"),
               clEnumValN(ExpPresetCurrent, "current",
                          "current-ISA limits re-imposed in the "
                          "wide format (control point)")));

namespace {

struct Knob {
  const char *Name;
  int ExpLimits::*Field;
  int Lo, Hi;
  int Current; // current-ISA value (control preset)
};

// Ranges and endpoint defaults mirror sail/platform.c exactly.
const Knob Knobs[] = {
    {"lanes", &ExpLimits::Lanes, 1, 8, 4},
    {"hands", &ExpLimits::Hands, 16, 32, 16},
    {"fibers", &ExpLimits::Fibers, 1, 64, 32},
    {"reach", &ExpLimits::Reach, 1, 128, 32},
    {"remote", &ExpLimits::Remote, 0, 2, 1},
    {"remotewrite", &ExpLimits::RemoteWrite, 0, 1, 0},
    {"dest", &ExpLimits::Dest, 0, 1, 0},
    {"alias", &ExpLimits::Alias, 1, 64, 16},
    {"stream", &ExpLimits::Stream, 1, 31, 7},
    {"result", &ExpLimits::Result, 1, 256, 96},
    {"loadwin", &ExpLimits::LoadWin, 1, 256, 96},
    {"storewin", &ExpLimits::StoreWin, 1, 128, 64},
    {"descwin", &ExpLimits::DescWin, 1, 384, 160},
    {"mailbox", &ExpLimits::Mailbox, 1, 32, 8},
    {"dep", &ExpLimits::Dep, 0, 255, 63},
    {"link", &ExpLimits::Link, 0, 255, 63},
    {"offset", &ExpLimits::Offset, 0, 32768, 256},
    {"remotehands", &ExpLimits::RemoteHands, 1, 28, 1},
    {"freehands", &ExpLimits::FreeHands, 1, 25, 9},
};

[[noreturn]] void expFatal(const Twine &Msg) {
  report_fatal_error(Twine("dagger experimental encoding: ") + Msg);
}

ExpLimits parseLimits() {
  ExpLimits L; // endpoint defaults
  if (ExpPreset == ExpPresetCurrent)
    for (const Knob &K : Knobs)
      L.*(K.Field) = K.Current;
  StringRef S = ExpLimitsOpt;
  while (!S.empty()) {
    StringRef Item;
    std::tie(Item, S) = S.split(",");
    auto Eq = Item.split("=");
    if (Eq.second.empty() && !Item.contains("="))
      expFatal(Twine("bad -dagger-exp-limits item '") + Item + "'");
    const Knob *Found = nullptr;
    for (const Knob &K : Knobs)
      if (Eq.first == K.Name)
        Found = &K;
    if (!Found)
      expFatal(Twine("unknown -dagger-exp-limits key '") + Eq.first + "'");
    int64_t V;
    if (Eq.second.getAsInteger(10, V))
      expFatal(Twine("bad -dagger-exp-limits value '") + Item + "'");
    if (V < Found->Lo || V > Found->Hi)
      expFatal(Twine("-dagger-exp-limits ") + Found->Name + "=" +
               Twine(V) + " outside " + Twine(Found->Lo) + ".." +
               Twine(Found->Hi));
    L.*(Found->Field) = int(V);
  }
  return L;
}

} // namespace

bool llvm::dagger::expEnabled() {
  // Validate the limit string even when inert, mirroring Sail.
  (void)expLimits();
  return ExpEnable || ExpPreset != ExpPresetNone;
}

const ExpLimits &llvm::dagger::expLimits() {
  static const ExpLimits L = parseLimits();
  return L;
}

std::string llvm::dagger::expLimitsString() {
  const ExpLimits &L = expLimits();
  std::string Out;
  raw_string_ostream OS(Out);
  bool First = true;
  for (const Knob &K : Knobs) {
    if (!First)
      OS << ",";
    First = false;
    OS << K.Name << "=" << L.*(K.Field);
  }
  return Out;
}
