//===-- DAGGERAsmParser.cpp - Parse DAGGER assembly -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Hand-written parser over the generated form table (DAGGEREncoding.h).
// Syntax: isa-encoding.md section 8.2 with the extensions recorded in
// docs/design/llvm-backend.md (dagger repo). Placement is the first
// operand: "add @+1, &h2, h3.5, s1.0", "li.64 @0.0, &h0, msg".
// Illegal encodings (section 10, MC-checkable subset) are rejected here
// via dagger::validate, shared with the disassembler.
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/DAGGEREncoding.h"
#include "MCTargetDesc/DAGGERExpEncoding.h"
#include "MCTargetDesc/DAGGERMCTargetDesc.h"
#include "TargetInfo/DAGGERTargetInfo.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCParser/AsmLexer.h"
#include "llvm/MC/MCParser/MCParsedAsmOperand.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Compiler.h"

using namespace llvm;
using namespace llvm::dagger;

namespace {

struct InstOperand : public MCParsedAsmOperand {
  MCInst Inst;
  SMLoc Loc;
  explicit InstOperand(const MCInst &I, SMLoc L) : Inst(I), Loc(L) {}
  bool isToken() const override { return false; }
  bool isImm() const override { return false; }
  bool isReg() const override { return false; }
  MCRegister getReg() const override { return MCRegister(); }
  bool isMem() const override { return false; }
  SMLoc getStartLoc() const override { return Loc; }
  SMLoc getEndLoc() const override { return Loc; }
  void print(raw_ostream &O, const MCAsmInfo &) const override {
    O << "<dagger-inst>";
  }
};

struct Placement {
  bool Present = false;
  bool IsAbs = false;
  int64_t Value = 0; // delta, or colour (lane<<5|fiber; lane<<6|fiber in
                     // experimental mode)
  // Experimental placement tag operand for this placement.
  int64_t tag() const {
    if (!Present)
      return -1;
    return IsAbs ? Value : placeTagDelta(int(Value));
  }
};

class DAGGERAsmParser : public MCTargetAsmParser {
  MCAsmParser &Parser;

  MCAsmParser &getParser() const { return Parser; }
  AsmLexer &getLexer() const { return Parser.getLexer(); }
  bool error(SMLoc L, const Twine &Msg) { return getParser().Error(L, Msg); }
  bool tokError(const Twine &Msg) {
    return getParser().Error(getLexer().getTok().getLoc(), Msg);
  }

  // Token helpers. All parse* return true on error.
  bool expect(AsmToken::TokenKind K, const char *What) {
    if (getLexer().isNot(K))
      return tokError(Twine("expected ") + What);
    getLexer().Lex();
    return false;
  }
  bool parseComma() { return expect(AsmToken::Comma, "','"); }
  bool parseInt(int64_t &V) {
    bool Neg = false;
    if (getLexer().is(AsmToken::Minus)) {
      Neg = true;
      getLexer().Lex();
    } else if (getLexer().is(AsmToken::Plus)) {
      getLexer().Lex();
    }
    if (getLexer().isNot(AsmToken::Integer))
      return tokError("expected integer");
    V = getLexer().getTok().getIntVal();
    if (Neg)
      V = -V;
    getLexer().Lex();
    return false;
  }
  bool parseExpr(const MCExpr *&E) {
    SMLoc End;
    return getParser().parseExpression(E, End);
  }
  // Expression that must be a plain integer if it is constant; symbols pass
  // through as expr operands. Sets IsExpr.
  bool parseImmOrExpr(const MCExpr *&E, int64_t &V, bool &IsExpr) {
    if (parseExpr(E))
      return true;
    if (const auto *CE = dyn_cast<MCConstantExpr>(E)) {
      V = CE->getValue();
      IsExpr = false;
    } else {
      IsExpr = true;
    }
    return false;
  }

  bool parsePlacement(Placement &P);
  bool parseSrc(int64_t &S, bool AllowShort, bool &WasShort);
  bool parseDst(int64_t &D, bool &Present,
                bool CommaRequired = true);
  bool parseBracketFields(
      SmallVectorImpl<std::pair<std::string, int64_t>> &Fields,
      SmallVectorImpl<std::string> &Flags);
  bool parseKeyValues(
      SmallVectorImpl<std::pair<std::string, int64_t>> &Fields,
      SmallVectorImpl<std::string> &Flags, bool Bracketed);

  bool finishInst(const Form &F, MCInst &Inst, SMLoc Loc,
                  OperandVector &Operands);
  bool parseInstructionBody(StringRef Name, SMLoc Loc,
                            OperandVector &Operands);
  bool parseInstructionBodyX(StringRef Name, SMLoc Loc,
                             OperandVector &Operands);

public:
  DAGGERAsmParser(const MCSubtargetInfo &STI, MCAsmParser &Parser,
                  const MCInstrInfo &MII)
      : MCTargetAsmParser(STI, MII), Parser(Parser) {
    MCAsmParserExtension::Initialize(Parser);
  }

  bool parseRegister(MCRegister &Reg, SMLoc &StartLoc,
                     SMLoc &EndLoc) override {
    return tokError("DAGGER has no named registers");
  }
  ParseStatus tryParseRegister(MCRegister &Reg, SMLoc &StartLoc,
                               SMLoc &EndLoc) override {
    return ParseStatus::NoMatch;
  }
  bool parseInstruction(ParseInstructionInfo &Info, StringRef Name,
                        SMLoc NameLoc, OperandVector &Operands) override;
  ParseStatus parseDirective(AsmToken DirectiveID) override;
  bool matchAndEmitInstruction(SMLoc IDLoc, unsigned &Opcode,
                               OperandVector &Operands, MCStreamer &Out,
                               uint64_t &ErrorInfo,
                               bool MatchingInlineAsm) override;
  void convertToMapAndConstraints(unsigned Kind,
                                  const OperandVector &Operands) override {}
};

// "@+<delta>" or "@<lane>.<fiber>" as first operand, followed by comma
// (comma consumed here when present). No placement: Present=false.
bool DAGGERAsmParser::parsePlacement(Placement &P) {
  if (getLexer().isNot(AsmToken::At))
    return false;
  getLexer().Lex(); // '@'
  P.Present = true;
  if (getLexer().is(AsmToken::Plus)) {
    getLexer().Lex();
    int64_t D;
    if (parseInt(D))
      return true;
    P.IsAbs = false;
    P.Value = D;
  } else if (getLexer().is(AsmToken::Real)) {
    // "0.0" may lex as a real token.
    StringRef S = getLexer().getTok().getString();
    auto Parts = S.split('.');
    int64_t Lane, Fiber;
    if (Parts.first.getAsInteger(10, Lane) ||
        Parts.second.getAsInteger(10, Fiber))
      return tokError("expected @<lane>.<fiber>");
    if (Lane < 0 || Lane > 7 || Fiber < 0 ||
        Fiber > (expEnabled() ? 63 : 31))
      return tokError("placement lane/fiber out of range");
    getLexer().Lex();
    P.IsAbs = true;
    P.Value = colourOf(int(Lane), int(Fiber));
  } else {
    int64_t Lane, Fiber;
    if (parseInt(Lane))
      return true;
    if (expect(AsmToken::Dot, "'.' in @<lane>.<fiber>"))
      return true;
    if (parseInt(Fiber))
      return true;
    if (Lane < 0 || Lane > 7 || Fiber < 0 ||
        Fiber > (expEnabled() ? 63 : 31))
      return tokError("placement lane/fiber out of range");
    P.IsAbs = true;
    P.Value = colourOf(int(Lane), int(Fiber));
  }
  if (getLexer().is(AsmToken::Comma))
    getLexer().Lex();
  return false;
}

// Full source: h<hand>.<dist> | L<lane>.<dist> | zero|fib|sp|lr.
// Short source (RR32 src2): s<hand>.<dist>.
// Experimental mode adds r<lane>.<hand>.<dist> (ring, any hand),
// res<dist> (load-result), f<lane>.<fiber> (fiber register) and
// the tls|lane|pc|cursor specials; h/L distances widen to the
// reach limit (h names lane 0, L names hand 0 -- the current-syntax
// compatibility assumption for skeleton/runtime code).
bool DAGGERAsmParser::parseSrc(int64_t &S, bool AllowShort, bool &WasShort) {
  WasShort = false;
  if (getLexer().isNot(AsmToken::Identifier))
    return tokError("expected source operand (h<hand>.<dist>, L<lane>.<dist>, "
                    "zero, fib, sp, lr)");
  StringRef Id = getLexer().getTok().getIdentifier();
  SMLoc Loc = getLexer().getTok().getLoc();
  if (Id == "zero" || Id == "fib" || Id == "sp" || Id == "lr") {
    S = Id == "zero" ? srcZero() : Id == "fib" ? srcFib() : Id == "sp" ? srcSp()
                                                                    : srcLr();
    getLexer().Lex();
    return false;
  }
  if (expEnabled()) {
    if (Id == "tls" || Id == "lane" || Id == "pc" || Id == "cursor") {
      S = xSrcSpec(Id == "tls" ? 4 : Id == "lane" ? 5 : Id == "pc" ? 6 : 7);
      getLexer().Lex();
      return false;
    }
    if (Id.starts_with("res")) {
      int64_t Dist;
      if (Id.substr(3).getAsInteger(10, Dist) || Dist < 0 || Dist > 255)
        return error(Loc, "expected res<dist>");
      S = xSrcResult(int(Dist));
      getLexer().Lex();
      return false;
    }
    if (Id.size() >= 2 && Id[0] == 'r') {
      SmallVector<StringRef, 3> Parts;
      Id.substr(1).split(Parts, '.');
      int64_t Lane, Hand, Dist;
      if (Parts.size() != 3 || Parts[0].getAsInteger(10, Lane) ||
          Parts[1].getAsInteger(10, Hand) ||
          Parts[2].getAsInteger(10, Dist) || Lane < 0 || Lane > 15 ||
          Hand < 0 || Hand > 63 || Dist < 0 || Dist > 255)
        return error(Loc, "expected r<lane>.<hand>.<dist>");
      S = xSrcRing(int(Lane), int(Hand), int(Dist));
      getLexer().Lex();
      return false;
    }
    if (Id.size() >= 2 && Id[0] == 'f') {
      auto Parts = Id.substr(1).split('.');
      int64_t Lane, Fiber;
      if (Parts.first.getAsInteger(10, Lane) ||
          Parts.second.getAsInteger(10, Fiber) || Lane < 0 || Lane > 15 ||
          Fiber < 0 || Fiber > 255)
        return error(Loc, "expected f<lane>.<fiber>");
      S = xSrcFiber(int(Lane), int(Fiber));
      getLexer().Lex();
      return false;
    }
  }
  // The MC lexer keeps '.' inside identifiers: h<hand>.<dist> arrives
  // as one token.
  if (Id.size() < 4)
    return error(Loc, "expected source operand");
  char Prefix = Id[0];
  auto Parts = Id.substr(1).split('.');
  int64_t Field, Dist;
  if (Parts.first.getAsInteger(10, Field) ||
      Parts.second.getAsInteger(10, Dist))
    return error(Loc, "expected source operand");
  getLexer().Lex();
  if (Prefix == 'h') {
    if (Field < 0 || Field > 15 || Dist < 0 ||
        Dist > (expEnabled() ? 255 : 31))
      return error(Loc, "hand/distance out of range");
    S = packSrc(false, Field, Dist);
  } else if (Prefix == 'L') {
    if (Field < 0 || Field > 7 || Dist < 0 ||
        Dist > (expEnabled() ? 255 : 31))
      return error(Loc, "lane/distance out of range");
    S = packSrc(true, Field, Dist);
  } else if (Prefix == 's' && AllowShort) {
    if (Field < 0 || Field > 15 || Dist < 0 || Dist > 7)
      return error(Loc, "short source hand/distance out of range");
    S = packShort(Field, Dist);
    WasShort = true;
  } else {
    return error(Loc, "expected source operand");
  }
  return false;
}

// Optional destination prefix: &h<n> (DUAL) or >h<n> (HAND), then comma.
// Experimental mode adds &h<n>@<lane> / >h<n>@<lane> (remote write),
// &lr|&sp|&fib|&tls (fiber+spec), >lr|>sp|>fib|>tls (spec only) and
// the bare token `none` (no destination).
bool DAGGERAsmParser::parseDst(int64_t &D, bool &Present,
                               bool CommaRequired) {
  D = dstFiber();
  Present = false;
  if (expEnabled() && getLexer().is(AsmToken::Identifier) &&
      getLexer().getTok().getIdentifier() == "none") {
    getLexer().Lex();
    D = xDst(0, 0, 0, false);
    Present = true;
    return CommaRequired ? parseComma() : false;
  }
  int Mode;
  if (getLexer().is(AsmToken::Amp))
    Mode = 1;
  else if (getLexer().is(AsmToken::Greater))
    Mode = 2;
  else
    return false;
  getLexer().Lex();
  if (getLexer().isNot(AsmToken::Identifier))
    return tokError("expected h<hand> after destination prefix");
  StringRef Id = getLexer().getTok().getIdentifier();
  if (expEnabled() &&
      (Id == "lr" || Id == "sp" || Id == "fib" || Id == "tls")) {
    int Spec = Id == "lr" ? 0 : Id == "sp" ? 1 : Id == "fib" ? 2 : 4;
    getLexer().Lex();
    D = xDst(Mode == 1 ? 5 : 4, Spec, 0, false);
    Present = true;
    return CommaRequired ? parseComma() : false;
  }
  int64_t Hand;
  if (Id.size() < 2 || Id[0] != 'h' || Id.substr(1).getAsInteger(10, Hand) ||
      Hand < 0 || Hand > (expEnabled() ? 63 : 15))
    return tokError("expected h<hand> after destination prefix");
  getLexer().Lex();
  D = packDst(Mode, Hand);
  Present = true;
  if (expEnabled() && getLexer().is(AsmToken::At)) {
    getLexer().Lex();
    int64_t Lane;
    if (parseInt(Lane) || Lane < 0 || Lane > 15)
      return tokError("expected destination lane after '@'");
    D = xDst(Mode == 1 ? 2 : 3, int(Hand), int(Lane), true);
  }
  return CommaRequired ? parseComma() : false;
}

// key=value / flag lists, bracketed "[...]" or bare "k=v, k=v" to EOL.
// Values: integer or identifier (rfo). Flags: bare identifiers.
bool DAGGERAsmParser::parseKeyValues(
    SmallVectorImpl<std::pair<std::string, int64_t>> &Fields,
    SmallVectorImpl<std::string> &Flags, bool Bracketed) {
  if (Bracketed) {
    if (getLexer().isNot(AsmToken::LBrac))
      return false; // optional
    getLexer().Lex();
  }
  while (true) {
    if (Bracketed && getLexer().is(AsmToken::RBrac)) {
      getLexer().Lex();
      return false;
    }
    if (!Bracketed && getLexer().is(AsmToken::EndOfStatement))
      return false;
    if (getLexer().isNot(AsmToken::Identifier))
      return tokError("expected field name");
    std::string Key = getLexer().getTok().getIdentifier().str();
    getLexer().Lex();
    if (getLexer().is(AsmToken::Equal)) {
      getLexer().Lex();
      int64_t V;
      if (getLexer().is(AsmToken::Identifier)) {
        StringRef Id = getLexer().getTok().getIdentifier();
        if (Id == "rfo")
          V = 1;
        else if (Id == "demand")
          V = 0;
        else
          return tokError("expected field value");
        getLexer().Lex();
      } else if (parseInt(V)) {
        return true;
      }
      Fields.push_back({Key, V});
    } else {
      Flags.push_back(Key);
    }
    if (getLexer().is(AsmToken::Comma)) {
      getLexer().Lex();
      continue;
    }
    if (Bracketed) {
      if (expect(AsmToken::RBrac, "']'"))
        return true;
      return false;
    }
    return false;
  }
}

bool DAGGERAsmParser::parseBracketFields(
    SmallVectorImpl<std::pair<std::string, int64_t>> &Fields,
    SmallVectorImpl<std::string> &Flags) {
  return parseKeyValues(Fields, Flags, /*Bracketed=*/true);
}

static std::optional<int64_t>
fieldVal(const SmallVectorImpl<std::pair<std::string, int64_t>> &Fields,
         StringRef Key) {
  for (auto &KV : Fields)
    if (KV.first == Key)
      return KV.second;
  return std::nullopt;
}
static bool hasFlag(const SmallVectorImpl<std::string> &Flags, StringRef F) {
  for (auto &S : Flags)
    if (S == F)
      return true;
  return false;
}

namespace {

const Form *formByOpcode(unsigned Opcode) { return formForOpcode(Opcode); }

int64_t signExtendField(int64_t V, int Width) {
  uint64_t Mask = (1ULL << Width) - 1;
  V &= static_cast<int64_t>(Mask);
  if (V & (1LL << (Width - 1)))
    V -= (1LL << Width);
  return V;
}

struct Builder {
  MCInst Inst;
  int64_t Ops[8] = {};
  void imm(unsigned I, int64_t V) {
    while (Inst.getNumOperands() <= I)
      Inst.addOperand(MCOperand::createImm(0));
    Inst.getOperand(I) = MCOperand::createImm(V);
    Ops[I] = V;
  }
  void expr(unsigned I, const MCExpr *E) {
    while (Inst.getNumOperands() <= I)
      Inst.addOperand(MCOperand::createImm(0));
    Inst.getOperand(I) = MCOperand::createExpr(E);
    Ops[I] = 0;
  }
};

} // namespace

bool DAGGERAsmParser::finishInst(const Form &F, MCInst &Inst, SMLoc Loc,
                                 OperandVector &Operands) {
  Inst.setOpcode(F.Opcode);
  Inst.setLoc(Loc);
  Operands.push_back(std::make_unique<InstOperand>(Inst, Loc));
  return false;
}

// Validate + finish. Builder holds operand values for validate();
// experimental mode validates the MCInst against the active limits.
#define FINISH(FORM, B)                                                        \
  do {                                                                         \
    (B).Inst.setOpcode((FORM).Opcode);                                         \
    if (expEnabled()) {                                                        \
      if (auto E = validateX((B).Inst))                                        \
        return error(Loc, *E);                                                 \
    } else if (auto E = validate(FORM, (B).Ops, daggerLaneLimit(getSTI()))) {  \
      return error(Loc, *E);                                                   \
    }                                                                          \
    return finishInst(FORM, (B).Inst, Loc, Operands);                          \
  } while (0)

#define FINISH_OP(OPCODE, B)                                                   \
  do {                                                                         \
    (B).Inst.setOpcode(OPCODE);                                                \
    if (auto E = validateX((B).Inst))                                          \
      return error(Loc, *E);                                                   \
    (B).Inst.setLoc(Loc);                                                      \
    Operands.push_back(std::make_unique<InstOperand>((B).Inst, Loc));          \
    return false;                                                              \
  } while (0)

bool DAGGERAsmParser::parseInstructionBody(StringRef Name, SMLoc Loc,
                                           OperandVector &Operands) {
  if (Name.starts_with("x."))
    return parseInstructionBodyX(Name, Loc, Operands);
  Placement P;
  // Fiber-less forms reject placement below via requireNone().
  auto requireDelta = [&](int Width, int64_t &Out) -> bool {
    if (P.Present && P.IsAbs)
      return error(Loc, "this form takes a delta placement (@+<k>)");
    Out = P.Present ? P.Value : 0;
    // Experimental delta field is 7 bits for every form.
    int Max = expEnabled() ? 128 : (1 << Width);
    if (Out < 0 || Out >= Max)
      return error(Loc, "fiber delta out of range for this form");
    return false;
  };
  // Absolute-placement operand. In experimental mode this is the
  // placement tag: any placement (absolute, delta, or omitted
  // fiber-less) is accepted, matching the X syntax.
  auto requireAbs = [&](int64_t &Out) -> bool {
    if (expEnabled()) {
      if (P.Present && !P.IsAbs && (P.Value < 0 || P.Value >= 128))
        return error(Loc, "fiber delta out of range");
      Out = P.tag();
      return false;
    }
    if (!P.Present || !P.IsAbs)
      return error(Loc, "this form requires an absolute placement "
                        "(@<lane>.<fiber>)");
    Out = P.Value;
    return false;
  };
  auto requireNone = [&]() -> bool {
    if (P.Present)
      return error(Loc, "this form is fiber-less (no placement)");
    return false;
  };

  // Split mnemonic suffixes: base[.x][.size][.kind][.mode] etc. handled
  // per-family below; first try exact form mnemonics with simple syntax.
  StringRef Base = Name;
  std::string Suffix;
  // Width suffix .32/.48/.64/.16 on families that use it.
  int WidthSuffix = 0;
  for (int W : {16, 32, 48, 64}) {
    std::string S = "." + std::to_string(W);
    if (Name.ends_with(S)) {
      Base = Name.drop_back(S.size());
      WidthSuffix = W;
      break;
    }
  }

  // ---- descriptors: ldop[.x].<size>.<kind>.<mode> / stop[.x].<size> ----
  if (Name.starts_with("ldop") || Name.starts_with("stop")) {
    if (parsePlacement(P) || requireNone())
      return true;
    SmallVector<StringRef, 6> Parts;
    Name.split(Parts, '.');
    bool IsLoad = Parts[0] == "ldop";
    size_t I = 1;
    bool Ext = I < Parts.size() && Parts[I] == "x";
    if (Ext)
      ++I;
    if (expEnabled())
      Ext = true; // one descriptor form; fields widen to the limits
    auto sizeOf = [](StringRef S) -> int {
      return S == "b" ? 0 : S == "h" ? 1 : S == "w" ? 2 : S == "d" ? 3 : -1;
    };
    if (I >= Parts.size() || sizeOf(Parts[I]) < 0)
      return error(Loc, "expected descriptor size (.b/.h/.w/.d)");
    int64_t Size = sizeOf(Parts[I++]);
    SmallVector<std::pair<std::string, int64_t>, 6> Fields;
    SmallVector<std::string, 2> Flags;
    Builder B;
    if (IsLoad) {
      auto kindOf = [](StringRef S) -> int {
        return S == "se" ? 0 : S == "ze" ? 1 : S == "fp" ? 2 : S == "pf" ? 3 : -1;
      };
      auto modeOf = [](StringRef S) -> int {
        return S == "none" ? 0 : S == "unknown" ? 1 : S == "guaranteed" ? 2
               : S == "chained" ? 3 : -1;
      };
      if (I + 1 >= Parts.size() || kindOf(Parts[I]) < 0 ||
          modeOf(Parts[I + 1]) < 0 || I + 2 != Parts.size())
        return error(Loc, "expected ldop[.x].<size>.<kind>.<mode>");
      int64_t Kind = kindOf(Parts[I]), Mode = modeOf(Parts[I + 1]);
      if (parseBracketFields(Fields, Flags))
        return true;
      int64_t Stream = fieldVal(Fields, "stream").value_or(0);
      if (Stream < 0 || Stream > (expEnabled() ? 31 : 7))
        return error(Loc, "stream id out of range");
      if (!Ext) {
        if (fieldVal(Fields, "dep") || fieldVal(Fields, "class") ||
            hasFlag(Flags, "reuse") || fieldVal(Fields, "off"))
          return error(Loc, "dep/class/reuse need the extended form (ldop.x)");
        const Form &F = *formByOpcode(DAGGER::LDOP16);
        B.imm(0, Size); B.imm(1, Mode); B.imm(2, Stream); B.imm(3, Kind);
        FINISH(F, B);
      }
      int64_t Dep = 0;
      if (Mode == 2)
        Dep = fieldVal(Fields, "dep").value_or(0);
      if (Mode == 3)
        Dep = fieldVal(Fields, "class").value_or(0);
      if (Dep < 0 || Dep > (expEnabled() ? 255 : 63))
        return error(Loc, "dep/class out of range");
      bool Reuse = hasFlag(Flags, "reuse");
      int64_t Off = fieldVal(Fields, "off").value_or(0);
      if (Off < (expEnabled() ? -32768 : -256) ||
          Off > (expEnabled() ? 32767 : 255))
        return error(Loc, "descriptor offset out of range");
      const Form &F = *formByOpcode(DAGGER::LDOPX);
      B.imm(0, Size); B.imm(1, Mode); B.imm(2, Stream); B.imm(3, Kind);
      B.imm(4, Dep); B.imm(5, Reuse ? 1 : 0); B.imm(6, Off);
      FINISH(F, B);
    }
    if (I != Parts.size())
      return error(Loc, "expected stop[.x].<size>");
    if (parseBracketFields(Fields, Flags))
      return true;
    int64_t Class = fieldVal(Fields, "class").value_or(0);
    int64_t Link = fieldVal(Fields, "link").value_or(0);
    if (Class < 0 || Class > (expEnabled() ? 63 : 15))
      return error(Loc, "alias class out of range");
    if (!Ext) {
      if (hasFlag(Flags, "reuse") || fieldVal(Fields, "off"))
        return error(Loc, "reuse needs the extended form (stop.x)");
      if (Link < 0 || Link > 3)
        return error(Loc, "link out of range");
      const Form &F = *formByOpcode(DAGGER::STOP16);
      B.imm(0, Size); B.imm(1, Link); B.imm(2, Class);
      FINISH(F, B);
    }
    if (Link < 0 || Link > (expEnabled() ? 255 : 63))
      return error(Loc, "link out of range");
    bool Reuse = hasFlag(Flags, "reuse");
    int64_t Off = fieldVal(Fields, "off").value_or(0);
    if (Off < (expEnabled() ? -32768 : -256) ||
        Off > (expEnabled() ? 32767 : 255))
      return error(Loc, "descriptor offset out of range");
    const Form &F = *formByOpcode(DAGGER::STOPX);
    B.imm(0, Size); B.imm(1, Class); B.imm(2, Link);
    B.imm(3, Reuse ? 1 : 0); B.imm(4, Off);
    FINISH(F, B);
  }

  if (parsePlacement(P))
    return true;

  // ---- simple fiber-less forms ----
  if (Base == "setf" && !WidthSuffix) {
    if (requireNone())
      return true;
    int64_t Lane, Fiber;
    if (getLexer().is(AsmToken::Real)) {
      auto Parts = getLexer().getTok().getString().split('.');
      if (Parts.first.getAsInteger(10, Lane) ||
          Parts.second.getAsInteger(10, Fiber))
        return tokError("expected setf <lane>.<fiber>");
      getLexer().Lex();
    } else {
      if (parseInt(Lane) || expect(AsmToken::Dot, "'.'") || parseInt(Fiber))
        return true;
    }
    if (Lane < 0 || Lane > 7 || Fiber < 0 ||
        Fiber > (expEnabled() ? 63 : 31))
      return error(Loc, "lane/fiber out of range");
    Builder B;
    B.imm(0, colourOf(int(Lane), int(Fiber)));
    const Form &F = *formByOpcode(DAGGER::SETF);
    FINISH(F, B);
  }
  if (Base == "pad" && !WidthSuffix) {
    if (requireNone())
      return true;
    if (getLexer().isNot(AsmToken::Identifier))
      return tokError("expected pad h<hand>, <n>");
    StringRef Id = getLexer().getTok().getIdentifier();
    int64_t Hand;
    if (Id.size() < 2 || Id[0] != 'h' || Id.substr(1).getAsInteger(10, Hand))
      return tokError("expected pad h<hand>, <n>");
    getLexer().Lex();
    int64_t N;
    if (parseComma() || parseInt(N))
      return true;
    if (Hand < 0 || Hand > (expEnabled() ? 63 : 15) || N < 0 ||
        N > (expEnabled() ? 255 : 31))
      return error(Loc, "pad hand/count out of range");
    Builder B;
    B.imm(0, expEnabled() ? Hand : Hand); B.imm(1, N);
    const Form &F = *formByOpcode(DAGGER::PAD);
    FINISH(F, B);
  }
  if (Base == "nop" && !WidthSuffix) {
    if (requireNone())
      return true;
    Builder B;
    B.imm(0, 1); B.imm(1, 0); // pad lane 0 hand 1 in both encodings
    const Form &F = *formByOpcode(DAGGER::PAD);
    FINISH(F, B);
  }
  if ((Base == "ecall" || Base == "ebreak" || Base == "tret") &&
      WidthSuffix != 48) {
    if (requireNone())
      return true;
    int W = WidthSuffix ? WidthSuffix : 16;
    unsigned Op = Base == "ecall" ? (W == 16 ? DAGGER::ECALL16 : W == 32 ? DAGGER::ECALL32 : DAGGER::ECALL64)
                : Base == "ebreak" ? (W == 16 ? DAGGER::EBREAK16 : W == 32 ? DAGGER::EBREAK32 : DAGGER::EBREAK64)
                                   : (W == 16 ? DAGGER::TRET16 : W == 32 ? DAGGER::TRET32 : DAGGER::TRET64);
    Builder B;
    if (expEnabled())
      B.imm(0, -1); // fiber-less placement tag
    const Form &F = *formByOpcode(Op);
    FINISH(F, B);
  }
  if ((Base == "push" || Base == "pop") &&
      (WidthSuffix == 0 || WidthSuffix == 32)) {
    if (requireNone())
      return true;
    int64_t N;
    if (parseInt(N))
      return true;
    if (N < 1 || N > (expEnabled() ? 32 : 8))
      return error(Loc, "push/pop count out of range");
    unsigned Op = Base == "push"
                      ? (WidthSuffix == 32 ? DAGGER::PUSH32 : DAGGER::PUSH16)
                      : (WidthSuffix == 32 ? DAGGER::POP32 : DAGGER::POP16);
    const Form &F = *formByOpcode(Op);
    Builder B;
    B.imm(0, N + F.Aux);
    FINISH(F, B);
  }
  if (Base == "fence" && (WidthSuffix == 0 || WidthSuffix == 64)) {
    if (requireNone())
      return true;
    Builder B;
    if (expEnabled())
      B.imm(0, -1);
    const Form &F = *formByOpcode(WidthSuffix == 64 ? DAGGER::FENCE64
                                                    : DAGGER::FENCE32);
    FINISH(F, B);
  }
  if (Base == "call" && !WidthSuffix) {
    if (requireNone())
      return true;
    const MCExpr *E;
    if (parseExpr(E))
      return true;
    Builder B;
    B.expr(0, E);
    const Form &F = *formByOpcode(DAGGER::CALL32);
    FINISH(F, B);
  }
  if ((Base == "brz" || Base == "brnz") && !WidthSuffix) {
    if (requireNone())
      return true;
    int64_t Pred;
    bool Short;
    const MCExpr *E;
    if (parseSrc(Pred, false, Short) || parseComma() || parseExpr(E))
      return true;
    Builder B;
    B.imm(0, Pred); B.expr(1, E);
    const Form &F = *formByOpcode(Base == "brz" ? DAGGER::BRZ : DAGGER::BRNZ);
    FINISH(F, B);
  }
  if ((Name == "jmp" || Name == "callr" || Name == "ret") && !WidthSuffix) {
    if (requireNone())
      return true;
    Builder B;
    if (Name == "ret") {
      B.imm(0, srcLr()); B.imm(1, 0);
    } else {
      int64_t Src;
      bool Short;
      if (parseSrc(Src, false, Short))
        return true;
      B.imm(0, Src);
      if (getLexer().is(AsmToken::Comma)) {
        getLexer().Lex();
        const MCExpr *E;
        int64_t V;
        bool IsExpr;
        if (parseImmOrExpr(E, V, IsExpr))
          return true;
        if (IsExpr)
          B.expr(1, E);
        else {
          if (V < (expEnabled() ? -(1LL << 31) : -(1 << 23)) ||
              V >= (expEnabled() ? (1LL << 31) : (1 << 23)))
            return error(Loc, "jmp offset out of range");
          B.imm(1, V);
        }
      } else {
        B.imm(1, 0);
      }
    }
    const Form &F = *formByOpcode(Name == "callr" ? DAGGER::CALLR48
                                                  : DAGGER::JMP48);
    FINISH(F, B);
  }
  if ((Name == "jmp.x" || Name == "call.x") && !WidthSuffix) {
    int64_t Abs;
    if (requireAbs(Abs))
      return true;
    int64_t Src;
    bool Short;
    if (parseSrc(Src, false, Short))
      return true;
    Builder B;
    B.imm(0, Abs); B.imm(1, Src);
    if (getLexer().is(AsmToken::Comma)) {
      getLexer().Lex();
      const MCExpr *E;
      int64_t V;
      bool IsExpr;
      if (parseImmOrExpr(E, V, IsExpr))
        return true;
      if (IsExpr)
        B.expr(2, E);
      else {
        if (V < -(1LL << 31) || V >= (1LL << 31))
          return error(Loc, "call.x offset out of range");
        B.imm(2, V);
      }
    } else {
      B.imm(2, 0);
    }
    const Form &F = *formByOpcode(Name == "call.x" ? DAGGER::CALLX
                                                   : DAGGER::JMPX);
    FINISH(F, B);
  }
  if ((Base == "settls" || Base == "setsp" || Base == "setlr") &&
      !WidthSuffix) {
    if (requireNone())
      return true;
    int64_t Src;
    bool Short;
    if (parseSrc(Src, false, Short))
      return true;
    Builder B;
    B.imm(0, Src);
    const Form &F = *formByOpcode(Base == "settls" ? DAGGER::SETTLS
                                  : Base == "setsp" ? DAGGER::SETSP
                                                    : DAGGER::SETLR);
    FINISH(F, B);
  }

  // ---- delta forms: chain, br.s, tap.s, rdspec, br.cmp, rr3 ----
  {
    static const char *ChainNames[] = {"cadd", "csub", "cand", "cor",
                                       "cxor", "csll", "csrl", "csra"};
    for (int I = 0; I < 8; ++I) {
      if (Name == ChainNames[I]) {
        int64_t Delta, Imm;
        if (requireDelta(1, Delta) || parseInt(Imm))
          return true;
        if (expEnabled()) {
          if (Imm < INT32_MIN || Imm > INT32_MAX)
            return error(Loc, "chain immediate out of range");
        } else if (I < 2) {
          if (Imm < -16 || Imm > 31)
            return error(Loc, "chain immediate out of range");
          Imm = signExtendField(Imm, 5);
        } else if (Imm < 0 || Imm > 31) {
          return error(Loc, "chain immediate out of range");
        }
        Builder B;
        B.imm(0, Delta); B.imm(1, Imm);
        const Form &F = *formByMnemonic(Name, Syntax::Chain);
        FINISH(F, B);
      }
    }
  }
  if (Name == "brs.nz" || Name == "brs.z") {
    int64_t Delta;
    const MCExpr *E;
    if (requireDelta(1, Delta) || parseExpr(E))
      return true;
    Builder B;
    B.imm(0, expEnabled() ? placeTagDelta(int(Delta)) : Delta);
    B.expr(1, E);
    const Form &F = *formByOpcode(Name == "brs.nz" ? DAGGER::BRS_NZ
                                                   : DAGGER::BRS_Z);
    FINISH(F, B);
  }
  if (Name == "tap.s") {
    int64_t Delta;
    if (requireDelta(1, Delta))
      return true;
    if (getLexer().isNot(AsmToken::Identifier))
      return tokError("expected tap.s h<hand>");
    StringRef Id = getLexer().getTok().getIdentifier();
    int64_t Hand;
    if (Id.size() < 2 || Id[0] != 'h' || Id.substr(1).getAsInteger(10, Hand) ||
        Hand < 0 || Hand > (expEnabled() ? 63 : 15))
      return tokError("expected tap.s h<hand>");
    getLexer().Lex();
    Builder B;
    B.imm(0, Delta); B.imm(1, Hand);
    const Form &F = *formByOpcode(DAGGER::TAP_S);
    FINISH(F, B);
  }
  {
    static const char *SpecNames[] = {"rdtls", "rdlane", "rdpc", "rdcursor"};
    for (int I = 0; I < 4; ++I) {
      if (Name == SpecNames[I]) {
        int64_t Delta;
        if (requireDelta(1, Delta))
          return true;
        Builder B;
        B.imm(0, Delta);
        const Form &F = *formByMnemonic(Name, Syntax::Rdspec);
        FINISH(F, B);
      }
    }
  }
  {
    static const char *CmpNames[] = {"beq", "bne", "blt",
                                     "bge", "bltu", "bgeu"};
    for (int I = 0; I < 6; ++I) {
      if (Name == CmpNames[I]) {
        int64_t Delta, S1, S2;
        bool Short;
        const MCExpr *E;
        if (requireDelta(3, Delta) || parseSrc(S1, false, Short) ||
            parseComma() || parseSrc(S2, false, Short) || parseComma() ||
            parseExpr(E))
          return true;
        Builder B;
        B.imm(0, expEnabled() ? placeTagDelta(int(Delta)) : Delta);
        B.imm(1, S1); B.imm(2, S2); B.expr(3, E);
        const Form &F = *formByMnemonic(Name, Syntax::BrCmp);
        FINISH(F, B);
      }
    }
  }
  if (Name == "fma" || Name == "sel3") {
    int64_t Delta, Dst, S1, S2, S3;
    bool DstPresent, Short;
    if (expEnabled()) {
      Delta = P.tag();
      if (P.Present && !P.IsAbs && (P.Value < 0 || P.Value >= 128))
        return error(Loc, "fiber delta out of range");
    } else if (requireDelta(3, Delta)) {
      return true;
    }
    if (parseDst(Dst, DstPresent) || parseSrc(S1, false, Short) ||
        parseComma() || parseSrc(S2, false, Short) || parseComma() ||
        parseSrc(S3, false, Short))
      return true;
    Builder B;
    B.imm(0, Delta); B.imm(1, Dst); B.imm(2, S1); B.imm(3, S2); B.imm(4, S3);
    const Form &F = *formByOpcode(Name == "fma" ? DAGGER::FMA : DAGGER::SEL3);
    FINISH(F, B);
  }

  // ---- RR / RI families ----
  {
    static const char *RRNames[] = {"add", "sub", "and", "or",  "xor",
                                    "sll", "srl", "sra", "slt", "sltu"};
    static const char *RINames[] = {"addi", "andi", "ori",  "xori", "slli",
                                    "srli", "srai", "slti", "sltiu", "seli"};
    int RRIdx = -1, RIIdx = -1;
    for (int I = 0; I < 10; ++I) {
      if (Base == RRNames[I]) RRIdx = I;
      if (Base == RINames[I]) RIIdx = I;
    }
    bool IsSel = Base == "sel";
    if (RRIdx >= 0 || IsSel) {
      int64_t Dst, S1, S2;
      bool DstPresent, WasShort;
      if (parseDst(Dst, DstPresent) || parseSrc(S1, false, WasShort) ||
          parseComma() || parseSrc(S2, true, WasShort))
        return true;
      bool Use32;
      if (WidthSuffix == 32) Use32 = true;
      else if (WidthSuffix == 48) Use32 = false;
      else if (WidthSuffix) return error(Loc, "bad width suffix");
      else Use32 = WasShort;
      if (Use32 && !WasShort)
        return error(Loc, "32-bit form needs a short source (s<hand>.<dist>)");
      if (!Use32 && WasShort)
        return error(Loc, "48-bit form needs a full source");
      if (IsSel && !Use32)
        return error(Loc, "sel with full sources is sel.c (chain) or sel3");
      Builder B;
      if (Use32) {
        int64_t Delta;
        if (requireDelta(2, Delta))
          return true;
        B.imm(0, Delta); B.imm(1, Dst); B.imm(2, S1); B.imm(3, S2);
        const Form &F = *formByOpcode(IsSel ? DAGGER::SEL32
                                            : formByMnemonic(Base, Syntax::RR32)->Opcode);
        FINISH(F, B);
      }
      int64_t Abs;
      if (requireAbs(Abs))
        return true;
      B.imm(0, Abs); B.imm(1, Dst); B.imm(2, S1); B.imm(3, S2);
      const Form &F = *formByMnemonic(Base, Syntax::RR48);
      FINISH(F, B);
    }
    if (RIIdx >= 0) {
      int64_t Dst, S1, Imm;
      bool DstPresent, Short;
      if (parseDst(Dst, DstPresent) || parseSrc(S1, false, Short) ||
          parseComma() || parseInt(Imm))
        return true;
      bool Shift = RIIdx >= 4 && RIIdx <= 6;
      bool Logic = RIIdx >= 1 && RIIdx <= 3;
      bool Use32;
      if (WidthSuffix == 32) Use32 = true;
      else if (WidthSuffix == 48) Use32 = false;
      else if (WidthSuffix) return error(Loc, "bad width suffix");
      else if (P.Present) Use32 = !P.IsAbs;
      else Use32 = Shift ? (Imm >= 0 && Imm <= 63)
                   : Logic ? (Imm >= -64 && Imm <= 127)
                           : (Imm >= -64 && Imm <= 63);
      Builder B;
      if (Use32) {
        int64_t Delta;
        if (requireDelta(2, Delta))
          return true;
        int64_t V;
        if (expEnabled()) {
          if (Shift && (Imm < 0 || Imm > 63))
            return error(Loc, "shift amount out of range");
          if (Imm < INT32_MIN || Imm > UINT32_MAX)
            return error(Loc, "immediate out of range for imm32");
          V = int32_t(uint32_t(Imm));
        } else if (Shift) {
          if (Imm < 0 || Imm > 63)
            return error(Loc, "shift amount out of range");
          V = Imm;
        } else if (Logic) {
          if (Imm < -64 || Imm > 127)
            return error(Loc, "immediate out of range for 32-bit form");
          V = Imm & 0x7F;
        } else {
          if (Imm < -64 || Imm > 127)
            return error(Loc, "immediate out of range for 32-bit form");
          V = signExtendField(Imm, 7);
        }
        static const unsigned Ops32[] = {
            DAGGER::ADDI32, DAGGER::ANDI32, DAGGER::ORI32, DAGGER::XORI32,
            DAGGER::SLLI32, DAGGER::SRLI32, DAGGER::SRAI32, DAGGER::SLTI32,
            DAGGER::SLTIU32, DAGGER::SELI32};
        B.imm(0, Delta); B.imm(1, Dst); B.imm(2, S1); B.imm(3, V);
        const Form &F = *formByOpcode(Ops32[RIIdx]);
        FINISH(F, B);
      }
      int64_t Abs;
      if (requireAbs(Abs))
        return true;
      int64_t V;
      if (expEnabled()) {
        if (Shift && (Imm < 0 || Imm > 63))
          return error(Loc, "shift amount out of range");
        if (Imm < INT32_MIN || Imm > UINT32_MAX)
          return error(Loc, "immediate out of range for imm32");
        V = int32_t(uint32_t(Imm));
      } else if (Shift) {
        if (Imm < 0 || Imm > 63)
          return error(Loc, "shift amount out of range");
        V = Imm;
      } else if (Logic) {
        if (Imm < -32768 || Imm > 65535)
          return error(Loc, "immediate out of range for 48-bit form");
        V = Imm & 0xFFFF;
      } else {
        if (Imm < -32768 || Imm > 65535)
          return error(Loc, "immediate out of range for 48-bit form");
        V = signExtendField(Imm, 16);
      }
      static const unsigned Ops48[] = {
          DAGGER::ADDI48, DAGGER::ANDI48, DAGGER::ORI48, DAGGER::XORI48,
          DAGGER::SLLI48, DAGGER::SRLI48, DAGGER::SRAI48, DAGGER::SLTI48,
          DAGGER::SLTIU48, DAGGER::SELI48};
      B.imm(0, Abs); B.imm(1, Dst); B.imm(2, S1); B.imm(3, V);
      const Form &F = *formByOpcode(Ops48[RIIdx]);
      FINISH(F, B);
    }
  }
  {
    // RR48-only: M extension + sel.c
    static const char *MNames[] = {"mul", "mulh", "mulhu", "mulhsu",
                                   "div", "divu", "rem",   "remu"};
    int MIdx = -1;
    for (int I = 0; I < 8; ++I)
      if (Name == MNames[I])
        MIdx = I;
    if (MIdx >= 0 || Name == "sel.c") {
      int64_t Abs, Dst, S1, S2;
      bool DstPresent, Short;
      if (requireAbs(Abs) || parseDst(Dst, DstPresent) ||
          parseSrc(S1, false, Short) || parseComma() ||
          parseSrc(S2, false, Short))
        return true;
      Builder B;
      B.imm(0, Abs); B.imm(1, Dst); B.imm(2, S1); B.imm(3, S2);
      const Form &F = *formByOpcode(Name == "sel.c" ? DAGGER::SEL_C
                                                    : formByMnemonic(Name, Syntax::RR48)->Opcode);
      FINISH(F, B);
    }
  }
  if (Base == "addsp" && (WidthSuffix == 0 || WidthSuffix == 48)) {
    int64_t Imm;
    if (parseInt(Imm))
      return true;
    Builder B;
    if (expEnabled()) {
      if (Imm < INT32_MIN || Imm > INT32_MAX)
        return error(Loc, "addsp immediate out of range");
      B.imm(0, P.tag());
      B.imm(1, packDst(3, 1));
      B.imm(2, srcSp());
      B.imm(3, int32_t(uint32_t(Imm)));
      const Form &F = *formByOpcode(DAGGER::ADDI48);
      FINISH(F, B);
    }
    if (WidthSuffix == 48) {
      int64_t Abs;
      if (requireAbs(Abs))
        return true;
      if (Imm < -32768 || Imm > 65535)
        return error(Loc, "addsp immediate out of range");
      B.imm(0, Abs);
      B.imm(1, packDst(3, 1));
      B.imm(2, srcSp());
      B.imm(3, signExtendField(Imm, 16));
      const Form &F = *formByOpcode(DAGGER::ADDI48);
      FINISH(F, B);
    }
    int64_t Delta;
    if (requireDelta(2, Delta))
      return true;
    if (Imm < -64 || Imm > 127)
      return error(Loc, "addsp immediate out of range");
    B.imm(0, Delta);
    B.imm(1, packDst(3, 1));
    B.imm(2, srcSp());
    B.imm(3, signExtendField(Imm, 7));
    const Form &F = *formByOpcode(DAGGER::ADDI32);
    FINISH(F, B);
  }
  if (Base == "mov" && !WidthSuffix) {
    int64_t Dst, S1;
    bool DstPresent, Short;
    if (parseDst(Dst, DstPresent) || parseSrc(S1, false, Short))
      return true;
    Builder B;
    if (P.Present && P.IsAbs) {
      B.imm(0, P.Value); B.imm(1, Dst); B.imm(2, S1); B.imm(3, srcZero());
      const Form &F = *formByOpcode(DAGGER::ADD48);
      FINISH(F, B);
    }
    int64_t Delta;
    if (requireDelta(2, Delta))
      return true;
    B.imm(0, Delta); B.imm(1, Dst); B.imm(2, S1); B.imm(3, 0);
    const Form &F = *formByOpcode(DAGGER::ADDI32);
    FINISH(F, B);
  }
  if (Base == "neg" && !WidthSuffix) {
    int64_t Dst, S2;
    bool DstPresent, WasShort;
    if (parseDst(Dst, DstPresent) || parseSrc(S2, true, WasShort))
      return true;
    Builder B;
    if (WasShort) {
      int64_t Delta;
      if (requireDelta(2, Delta))
        return true;
      B.imm(0, Delta); B.imm(1, Dst); B.imm(2, srcZero()); B.imm(3, S2);
      const Form &F = *formByOpcode(DAGGER::SUB32);
      FINISH(F, B);
    }
    int64_t Abs;
    if (requireAbs(Abs))
      return true;
    B.imm(0, Abs); B.imm(1, Dst); B.imm(2, srcZero()); B.imm(3, S2);
    const Form &F = *formByOpcode(DAGGER::SUB48);
    FINISH(F, B);
  }
  if (Base == "li" && (WidthSuffix == 0 || WidthSuffix == 48 ||
                       WidthSuffix == 64)) {
    int64_t Abs, Dst;
    bool DstPresent;
    if (requireAbs(Abs) || parseDst(Dst, DstPresent))
      return true;
    const MCExpr *E;
    int64_t V;
    bool IsExpr;
    if (parseImmOrExpr(E, V, IsExpr))
      return true;
    Builder B;
    B.imm(0, Abs); B.imm(1, Dst);
    if (expEnabled()) {
      if (IsExpr)
        B.expr(2, E);
      else
        B.imm(2, V);
      const Form &F = *formByOpcode(DAGGER::LI64);
      FINISH(F, B);
    }
    int W = WidthSuffix;
    if (!W)
      W = (!IsExpr && V >= -(1 << 25) && V < (1 << 25)) ? 48 : 64;
    if (IsExpr) {
      B.expr(2, E);
    } else {
      int Bits = W == 48 ? 26 : 42;
      if (V < -(1LL << (Bits - 1)) || V >= (1LL << Bits))
        return error(Loc, "li immediate out of range");
      B.imm(2, signExtendField(V, Bits));
    }
    const Form &F = *formByOpcode(W == 48 ? DAGGER::LI48 : DAGGER::LI64);
    FINISH(F, B);
  }

  // ---- FP ----
  {
    // Optional rm suffix.
    StringRef FPBase = Name;
    int64_t Rm = 7;
    static const std::pair<const char *, int> RmNames[] = {
        {".rne", 0}, {".rtz", 1}, {".rdn", 2},
        {".rup", 3}, {".rmm", 4}, {".dyn", 7}};
    for (auto &RN : RmNames) {
      if (Name.ends_with(RN.first)) {
        FPBase = Name.drop_back(strlen(RN.first));
        Rm = RN.second;
        break;
      }
    }
    static const char *ArithNames[] = {"fadd", "fsub", "fmul", "fdiv",
                                       "fsqrt", "fmin", "fmax"};
    int AIdx = -1;
    for (int I = 0; I < 7; ++I)
      if (FPBase == ArithNames[I])
        AIdx = I;
    bool IsChain = FPBase == "fma.c" || FPBase == "fsel.c";
    if (AIdx >= 0 || IsChain) {
      int64_t Abs, Dst, S1, S2 = 0;
      bool DstPresent, Short;
      if (requireAbs(Abs) || parseDst(Dst, DstPresent) ||
          parseSrc(S1, false, Short))
        return true;
      bool Unary = AIdx == 4; // fsqrt
      if (!Unary && (parseComma() || parseSrc(S2, false, Short)))
        return true;
      Builder B;
      B.imm(0, Abs); B.imm(1, Dst); B.imm(2, S1); B.imm(3, S2);
      B.imm(4, Rm);
      const Form &F = *formByOpcode(IsChain ? (FPBase == "fma.c"
                                                   ? DAGGER::FMA_C
                                                   : DAGGER::FSEL_C)
                                            : formByMnemonic(FPBase, AIdx == 4 ? Syntax::FPArith1
                                                     : Syntax::FPArith)->Opcode);
      FINISH(F, B);
    }
    static const char *MiscNames[] = {"feq",     "flt",     "fle",
                                      "fcvt.w.d", "fcvt.wu.d", "fcvt.d.w",
                                      "fcvt.d.wu", "fcvt.s.d", "fcvt.d.s",
                                      "fmv.d"};
    int MIdx = -1;
    for (int I = 0; I < 10; ++I)
      if (Name == MiscNames[I])
        MIdx = I;
    if (MIdx >= 0) {
      int64_t Abs, Dst, S1, S2 = 0;
      bool DstPresent, Short;
      if (requireAbs(Abs) || parseDst(Dst, DstPresent) ||
          parseSrc(S1, false, Short))
        return true;
      if (MIdx < 3 && (parseComma() || parseSrc(S2, false, Short)))
        return true;
      Builder B;
      B.imm(0, Abs); B.imm(1, Dst); B.imm(2, S1);
      if (MIdx < 3)
        B.imm(3, S2);
      const Form &F = *formByMnemonic(Name, MIdx < 3 ? Syntax::FPMisc : Syntax::FPMisc1);
      FINISH(F, B);
    }
  }

  // ---- streams / CSR / ldesc ----
  if (Name == "pfconf") {
    int64_t Abs, Stream, BaseSrc;
    bool Short;
    if (requireAbs(Abs) || parseInt(Stream) || parseComma() ||
        parseSrc(BaseSrc, false, Short) || parseComma())
      return true;
    SmallVector<std::pair<std::string, int64_t>, 6> Fields;
    SmallVector<std::string, 2> Flags;
    if (parseKeyValues(Fields, Flags, /*Bracketed=*/false))
      return true;
    int64_t FormV = fieldVal(Fields, "form").value_or(0);
    int64_t Stride = fieldVal(Fields, "stride").value_or(0);
    int64_t Intent = fieldVal(Fields, "intent").value_or(0);
    int64_t CountField;
    if (auto CF = fieldVal(Fields, "countfield")) {
      if (*CF < 0 || *CF > 65535)
        return error(Loc, "pfconf countfield out of range");
      CountField = *CF;
    } else if (FormV == 1) {
      int64_t Rows = fieldVal(Fields, "rows").value_or(0);
      int64_t RowLen = fieldVal(Fields, "rowlen").value_or(0);
      if (Rows < 1 || Rows > 64 || RowLen < 1 || RowLen > 64)
        return error(Loc, "pfconf rows/rowlen out of range (1-64)");
      CountField = ((Rows - 1) << 6) | (RowLen - 1);
    } else {
      int64_t Count = fieldVal(Fields, "count").value_or(0);
      if (Count < 1 || Count > (expEnabled() ? 65536 : 4096))
        return error(Loc, "pfconf count out of range");
      CountField = Count - 1;
    }
    if (Stream < 0 || Stream > (expEnabled() ? 31 : 7) ||
        Stride < (expEnabled() ? INT32_MIN : -32768) ||
        Stride > (expEnabled() ? INT32_MAX : 32767))
      return error(Loc, "pfconf stream/stride out of range");
    Builder B;
    B.imm(0, Abs); B.imm(1, Stream); B.imm(2, BaseSrc); B.imm(3, FormV);
    B.imm(4, Stride); B.imm(5, CountField); B.imm(6, Intent);
    const Form &F = *formByOpcode(DAGGER::PFCONF);
    FINISH(F, B);
  }
  if (Name == "ldesc") {
    int64_t Abs, Src, N;
    bool Short;
    if (requireAbs(Abs) || parseSrc(Src, false, Short) || parseComma() ||
        parseInt(N))
      return true;
    if (N < 1 || N > (expEnabled() ? 29 : 7))
      return error(Loc, "ldesc template count out of range");
    Builder B;
    B.imm(0, Abs); B.imm(1, Src); B.imm(2, N - 1);
    const Form &F = *formByOpcode(DAGGER::LDESC);
    FINISH(F, B);
  }
  if (Name == "rdcsr" || Name == "wrcsr") {
    int64_t Abs;
    if (requireAbs(Abs))
      return true;
    int64_t Csr;
    if (getLexer().is(AsmToken::Identifier)) {
      const CsrInfo *C = csrByName(getLexer().getTok().getIdentifier());
      if (!C)
        return tokError("unknown CSR name");
      Csr = C->Addr;
      getLexer().Lex();
    } else if (parseInt(Csr)) {
      return true;
    }
    Builder B;
    B.imm(0, Abs); B.imm(1, Csr);
    if (Name == "wrcsr") {
      int64_t Src;
      bool Short;
      if (parseComma() || parseSrc(Src, false, Short))
        return true;
      B.imm(2, Src);
      const Form &F = *formByOpcode(DAGGER::WRCSR);
      FINISH(F, B);
    }
    const Form &F = *formByOpcode(DAGGER::RDCSR);
    FINISH(F, B);
  }

  return error(Loc, Twine("unknown DAGGER mnemonic '") + Name + "'");
}


//===----------------------------------------------------------------------===//
// Experimental syntax: "x.<base>" mnemonics naming the 128-bit
// format directly (placement tag, X destination, X sources).
// Operand order matches the printer: [placement,] [destination,]
// sources/immediates. Requires -dagger-exp.
//===----------------------------------------------------------------------===//

bool DAGGERAsmParser::parseInstructionBodyX(StringRef Name, SMLoc Loc,
                                            OperandVector &Operands) {
  if (!expEnabled())
    return error(Loc, "experimental syntax requires -dagger-exp");
  StringRef Base = Name.drop_front(2); // after "x."
  Placement P;
  if (parsePlacement(P))
    return true;
  if (P.Present && !P.IsAbs && (P.Value < 0 || P.Value >= 128))
    return error(Loc, "fiber delta out of range");
  int64_t Tag = P.tag();
  auto noPlacement = [&]() -> bool {
    if (P.Present)
      return error(Loc, "this form is fiber-less (no placement)");
    return false;
  };
  Builder B;
  bool DstPresent, Short;
  int64_t Dst, S1, S2, S3;

  // Descriptors: x.ldop.<size>.<kind>.<mode> / x.stop.<size>.
  if (Base.starts_with("ldop.") || Base.starts_with("stop.")) {
    if (noPlacement())
      return true;
    SmallVector<StringRef, 6> Parts;
    Base.split(Parts, '.');
    bool IsLoad = Parts[0] == "ldop";
    auto sizeOf = [](StringRef S) -> int {
      return S == "b" ? 0 : S == "h" ? 1 : S == "w" ? 2 : S == "d" ? 3 : -1;
    };
    if (Parts.size() < 2 || sizeOf(Parts[1]) < 0)
      return error(Loc, "expected x.ldop.<size>.<kind>.<mode> / x.stop.<size>");
    int64_t Size = sizeOf(Parts[1]);
    SmallVector<std::pair<std::string, int64_t>, 6> Fields;
    SmallVector<std::string, 2> Flags;
    if (IsLoad) {
      auto kindOf = [](StringRef S) -> int {
        return S == "se" ? 0 : S == "ze" ? 1 : S == "fp" ? 2 : S == "pf" ? 3 : -1;
      };
      auto modeOf = [](StringRef S) -> int {
        return S == "none" ? 0 : S == "unknown" ? 1 : S == "guaranteed" ? 2
               : S == "chained" ? 3 : -1;
      };
      if (Parts.size() != 4 || kindOf(Parts[2]) < 0 || modeOf(Parts[3]) < 0)
        return error(Loc, "expected x.ldop.<size>.<kind>.<mode>");
      int64_t Kind = kindOf(Parts[2]), Mode = modeOf(Parts[3]);
      if (parseBracketFields(Fields, Flags))
        return true;
      int64_t Stream = fieldVal(Fields, "stream").value_or(0);
      int64_t Dep = Mode == 2 ? fieldVal(Fields, "dep").value_or(0)
                    : Mode == 3 ? fieldVal(Fields, "class").value_or(0)
                                : 0;
      bool Reuse = hasFlag(Flags, "reuse");
      int64_t Off = fieldVal(Fields, "off").value_or(0);
      if (Stream < 0 || Stream > 31 || Dep < 0 || Dep > 255 ||
          Off < -32768 || Off > 32767)
        return error(Loc, "descriptor field out of range");
      B.imm(0, Size); B.imm(1, Mode); B.imm(2, Stream); B.imm(3, Kind);
      B.imm(4, Dep); B.imm(5, Reuse ? 1 : 0); B.imm(6, Off);
      const Form &F = *formByOpcode(DAGGER::LDOPX);
      FINISH(F, B);
    }
    if (Parts.size() != 2)
      return error(Loc, "expected x.stop.<size>");
    if (parseBracketFields(Fields, Flags))
      return true;
    int64_t Class = fieldVal(Fields, "class").value_or(0);
    int64_t Link = fieldVal(Fields, "link").value_or(0);
    bool Reuse = hasFlag(Flags, "reuse");
    int64_t Off = fieldVal(Fields, "off").value_or(0);
    if (Class < 0 || Class > 63 || Link < 0 || Link > 255 ||
        Off < -32768 || Off > 32767)
      return error(Loc, "descriptor field out of range");
    B.imm(0, Size); B.imm(1, Class); B.imm(2, Link);
    B.imm(3, Reuse ? 1 : 0); B.imm(4, Off);
    const Form &F = *formByOpcode(DAGGER::STOPX);
    FINISH(F, B);
  }

  if (Base == "setf") {
    if (noPlacement())
      return true;
    int64_t Lane, Fiber;
    if (getLexer().is(AsmToken::Real)) {
      auto Parts = getLexer().getTok().getString().split('.');
      if (Parts.first.getAsInteger(10, Lane) ||
          Parts.second.getAsInteger(10, Fiber))
        return tokError("expected x.setf <lane>.<fiber>");
      getLexer().Lex();
    } else if (parseInt(Lane) || expect(AsmToken::Dot, "'.'") ||
               parseInt(Fiber)) {
      return true;
    }
    if (Lane < 0 || Lane > 7 || Fiber < 0 || Fiber > 63)
      return error(Loc, "lane/fiber out of range");
    B.imm(0, colourOf(int(Lane), int(Fiber)));
    const Form &F = *formByOpcode(DAGGER::SETF);
    FINISH(F, B);
  }
  if (Base == "pad") {
    if (noPlacement())
      return true;
    int64_t Lane, N;
    if (parseInt(Lane) || parseComma())
      return true;
    if (getLexer().isNot(AsmToken::Identifier))
      return tokError("expected x.pad <lane>, h<hand>, <n>");
    StringRef Id = getLexer().getTok().getIdentifier();
    int64_t Hand;
    if (Id.size() < 2 || Id[0] != 'h' || Id.substr(1).getAsInteger(10, Hand))
      return tokError("expected x.pad <lane>, h<hand>, <n>");
    getLexer().Lex();
    if (parseComma() || parseInt(N))
      return true;
    if (Lane < 0 || Lane > 15 || Hand < 0 || Hand > 63 || N < 0 || N > 255)
      return error(Loc, "pad lane/hand/count out of range");
    B.imm(0, (Lane << 6) | Hand); B.imm(1, N);
    const Form &F = *formByOpcode(DAGGER::PAD);
    FINISH(F, B);
  }
  if (Base == "ecall" || Base == "ebreak" || Base == "tret" ||
      Base == "fence") {
    B.imm(0, Tag);
    const Form &F = *formByOpcode(Base == "ecall"   ? DAGGER::ECALL16
                                  : Base == "ebreak" ? DAGGER::EBREAK16
                                  : Base == "tret"   ? DAGGER::TRET16
                                                     : DAGGER::FENCE32);
    FINISH(F, B);
  }
  if (Base == "push" || Base == "pop") {
    if (noPlacement())
      return true;
    int64_t N;
    if (parseInt(N))
      return true;
    if (N < 1 || N > 32)
      return error(Loc, "push/pop count out of range");
    const Form &F =
        *formByOpcode(Base == "push" ? DAGGER::PUSH16 : DAGGER::POP16);
    B.imm(0, N + F.Aux);
    FINISH(F, B);
  }
  if (Base == "call" || Base == "calln") {
    const MCExpr *E;
    if (parseExpr(E))
      return true;
    B.imm(0, Tag); B.expr(1, E);
    if (Base == "calln") {
      FINISH_OP(DAGGER::X_CALLN, B);
    }
    const Form &F = *formByOpcode(DAGGER::CALL32);
    FINISH(F, B);
  }
  if (Base == "brz" || Base == "brnz") {
    const MCExpr *E;
    if (parseSrc(S1, false, Short) || parseComma() || parseExpr(E))
      return true;
    B.imm(0, Tag); B.imm(1, S1); B.expr(2, E);
    const Form &F = *formByOpcode(Base == "brz" ? DAGGER::BRZ : DAGGER::BRNZ);
    FINISH(F, B);
  }
  if (Base == "jmp" || Base == "callr" || Base == "ret") {
    if (Base == "ret") {
      B.imm(0, Tag); B.imm(1, srcLr()); B.imm(2, 0);
    } else {
      if (parseSrc(S1, false, Short))
        return true;
      B.imm(0, Tag); B.imm(1, S1);
      if (getLexer().is(AsmToken::Comma)) {
        getLexer().Lex();
        const MCExpr *E;
        int64_t V;
        bool IsExpr;
        if (parseImmOrExpr(E, V, IsExpr))
          return true;
        if (IsExpr)
          B.expr(2, E);
        else {
          if (V < INT32_MIN || V > INT32_MAX)
            return error(Loc, "jump offset out of range");
          B.imm(2, V);
        }
      } else {
        B.imm(2, 0);
      }
    }
    const Form &F =
        *formByOpcode(Base == "callr" ? DAGGER::CALLR48 : DAGGER::JMP48);
    FINISH(F, B);
  }
  if (Base == "settls" || Base == "setsp" || Base == "setlr") {
    if (parseSrc(S1, false, Short))
      return true;
    B.imm(0, Tag); B.imm(1, S1);
    const Form &F = *formByOpcode(Base == "settls" ? DAGGER::SETTLS
                                  : Base == "setsp" ? DAGGER::SETSP
                                                    : DAGGER::SETLR);
    FINISH(F, B);
  }
  {
    static const char *ChainNames[] = {"cadd", "csub", "cand", "cor",
                                       "cxor", "csll", "csrl", "csra"};
    for (int I = 0; I < 8; ++I) {
      if (Base == ChainNames[I]) {
        int64_t Imm;
        if (parseDst(Dst, DstPresent) || parseInt(Imm))
          return true;
        if (Imm < INT32_MIN || Imm > INT32_MAX)
          return error(Loc, "chain immediate out of range");
        B.imm(0, Tag); B.imm(1, Dst); B.imm(2, Imm);
        const Form &F = *formByMnemonic(Base, Syntax::Chain);
        FINISH(F, B);
      }
    }
  }
  if (Base == "brs.nz" || Base == "brs.z") {
    const MCExpr *E;
    if (parseExpr(E))
      return true;
    B.imm(0, Tag); B.expr(1, E);
    const Form &F =
        *formByOpcode(Base == "brs.nz" ? DAGGER::BRS_NZ : DAGGER::BRS_Z);
    FINISH(F, B);
  }
  if (Base == "tap") {
    if (parseDst(Dst, DstPresent) || parseSrc(S1, false, Short))
      return true;
    B.imm(0, Tag); B.imm(1, Dst); B.imm(2, S1);
    const Form &F = *formByOpcode(DAGGER::TAP_S);
    FINISH(F, B);
  }
  {
    static const char *SpecNames[] = {"rdtls", "rdlane", "rdpc", "rdcursor"};
    for (int I = 0; I < 4; ++I) {
      if (Base == SpecNames[I]) {
        // Optional destination; absent at end of statement.
        Dst = dstFiber();
        if (!getLexer().is(AsmToken::EndOfStatement) &&
            parseDst(Dst, DstPresent, /*CommaRequired=*/false))
          return true;
        B.imm(0, Tag); B.imm(1, Dst);
        const Form &F = *formByMnemonic(Base, Syntax::Rdspec);
        FINISH(F, B);
      }
    }
  }
  {
    static const char *CmpNames[] = {"beq", "bne", "blt",
                                     "bge", "bltu", "bgeu"};
    for (int I = 0; I < 6; ++I) {
      if (Base == CmpNames[I]) {
        const MCExpr *E;
        if (parseSrc(S1, false, Short) || parseComma() ||
            parseSrc(S2, false, Short) || parseComma() || parseExpr(E))
          return true;
        B.imm(0, Tag); B.imm(1, S1); B.imm(2, S2); B.expr(3, E);
        const Form &F = *formByMnemonic(Base, Syntax::BrCmp);
        FINISH(F, B);
      }
    }
  }
  if (Base == "fma" || Base == "sel3" || Base == "madd") {
    if (parseDst(Dst, DstPresent) || parseSrc(S1, false, Short) ||
        parseComma() || parseSrc(S2, false, Short) || parseComma() ||
        parseSrc(S3, false, Short))
      return true;
    B.imm(0, Tag); B.imm(1, Dst); B.imm(2, S1); B.imm(3, S2); B.imm(4, S3);
    if (Base == "madd") {
      FINISH_OP(DAGGER::X_MADD, B);
    }
    const Form &F = *formByOpcode(Base == "fma" ? DAGGER::FMA : DAGGER::SEL3);
    FINISH(F, B);
  }
  {
    static const char *RRNames[] = {"add", "sub", "and", "or",  "xor",
                                    "sll", "srl", "sra", "slt", "sltu",
                                    "mul", "mulh", "mulhu", "mulhsu",
                                    "div", "divu", "rem", "remu", "sel.c"};
    for (const char *N : RRNames) {
      if (Base == N) {
        if (parseDst(Dst, DstPresent) || parseSrc(S1, false, Short) ||
            parseComma() || parseSrc(S2, false, Short))
          return true;
        B.imm(0, Tag); B.imm(1, Dst); B.imm(2, S1); B.imm(3, S2);
        const Form &F = Base == "sel.c"
                            ? *formByOpcode(DAGGER::SEL_C)
                            : *formByMnemonic(Base, Syntax::RR48);
        FINISH(F, B);
      }
    }
    static const char *RINames[] = {"addi", "andi", "ori",  "xori", "slli",
                                    "srli", "srai", "slti", "sltiu", "seli"};
    static const unsigned RIOps[] = {
        DAGGER::ADDI48, DAGGER::ANDI48, DAGGER::ORI48,  DAGGER::XORI48,
        DAGGER::SLLI48, DAGGER::SRLI48, DAGGER::SRAI48, DAGGER::SLTI48,
        DAGGER::SLTIU48, DAGGER::SELI48};
    for (int I = 0; I < 10; ++I) {
      if (Base == RINames[I]) {
        int64_t Imm;
        if (parseDst(Dst, DstPresent) || parseSrc(S1, false, Short) ||
            parseComma() || parseInt(Imm))
          return true;
        bool Shift = I >= 4 && I <= 6;
        if (Shift && (Imm < 0 || Imm > 63))
          return error(Loc, "shift amount out of range");
        if (Imm < INT32_MIN || Imm > UINT32_MAX)
          return error(Loc, "immediate out of range for imm32");
        B.imm(0, Tag); B.imm(1, Dst); B.imm(2, S1);
        B.imm(3, int32_t(uint32_t(Imm)));
        const Form &F = *formByOpcode(RIOps[I]);
        FINISH(F, B);
      }
    }
  }
  if (Base == "addsp") {
    int64_t Imm;
    if (parseInt(Imm))
      return true;
    if (Imm < INT32_MIN || Imm > INT32_MAX)
      return error(Loc, "addsp immediate out of range");
    B.imm(0, Tag); B.imm(1, packDst(3, 1)); B.imm(2, srcSp());
    B.imm(3, int32_t(uint32_t(Imm)));
    const Form &F = *formByOpcode(DAGGER::ADDI48);
    FINISH(F, B);
  }
  if (Base == "li") {
    if (parseDst(Dst, DstPresent))
      return true;
    const MCExpr *E;
    int64_t V;
    bool IsExpr;
    if (parseImmOrExpr(E, V, IsExpr))
      return true;
    B.imm(0, Tag); B.imm(1, Dst);
    if (IsExpr)
      B.expr(2, E);
    else
      B.imm(2, V);
    const Form &F = *formByOpcode(DAGGER::LI64);
    FINISH(F, B);
  }
  {
    StringRef FPBase = Base;
    int64_t Rm = 7;
    static const std::pair<const char *, int> RmNames[] = {
        {".rne", 0}, {".rtz", 1}, {".rdn", 2},
        {".rup", 3}, {".rmm", 4}, {".dyn", 7}};
    for (auto &RN : RmNames) {
      if (Base.ends_with(RN.first)) {
        FPBase = Base.drop_back(strlen(RN.first));
        Rm = RN.second;
        break;
      }
    }
    static const char *ArithNames[] = {"fadd", "fsub", "fmul", "fdiv",
                                       "fsqrt", "fmin", "fmax"};
    int AIdx = -1;
    for (int I = 0; I < 7; ++I)
      if (FPBase == ArithNames[I])
        AIdx = I;
    bool IsChain = FPBase == "fma.c" || FPBase == "fsel.c";
    if (AIdx >= 0 || IsChain) {
      S2 = 0;
      if (parseDst(Dst, DstPresent) || parseSrc(S1, false, Short))
        return true;
      bool Unary = AIdx == 4;
      if (!Unary && (parseComma() || parseSrc(S2, false, Short)))
        return true;
      B.imm(0, Tag); B.imm(1, Dst); B.imm(2, S1); B.imm(3, S2);
      B.imm(4, Rm);
      const Form &F = *formByOpcode(
          IsChain ? (FPBase == "fma.c" ? DAGGER::FMA_C : DAGGER::FSEL_C)
                  : formByMnemonic(FPBase, AIdx == 4 ? Syntax::FPArith1
                                                     : Syntax::FPArith)
                        ->Opcode);
      FINISH(F, B);
    }
    static const char *MiscNames[] = {"feq",     "flt",     "fle",
                                      "fcvt.w.d", "fcvt.wu.d", "fcvt.d.w",
                                      "fcvt.d.wu", "fcvt.s.d", "fcvt.d.s",
                                      "fmv.d"};
    int MIdx = -1;
    for (int I = 0; I < 10; ++I)
      if (Base == MiscNames[I])
        MIdx = I;
    if (MIdx >= 0) {
      S2 = 0;
      if (parseDst(Dst, DstPresent) || parseSrc(S1, false, Short))
        return true;
      if (MIdx < 3 && (parseComma() || parseSrc(S2, false, Short)))
        return true;
      B.imm(0, Tag); B.imm(1, Dst); B.imm(2, S1);
      if (MIdx < 3)
        B.imm(3, S2);
      const Form &F =
          *formByMnemonic(Base, MIdx < 3 ? Syntax::FPMisc : Syntax::FPMisc1);
      FINISH(F, B);
    }
  }
  if (Base == "pfconf") {
    int64_t Stream;
    if (parseInt(Stream) || parseComma() || parseSrc(S1, false, Short) ||
        parseComma())
      return true;
    SmallVector<std::pair<std::string, int64_t>, 6> Fields;
    SmallVector<std::string, 2> Flags;
    if (parseKeyValues(Fields, Flags, /*Bracketed=*/false))
      return true;
    int64_t FormV = fieldVal(Fields, "form").value_or(0);
    int64_t Stride = fieldVal(Fields, "stride").value_or(0);
    int64_t Intent = fieldVal(Fields, "intent").value_or(0);
    int64_t CountField;
    if (auto CF = fieldVal(Fields, "countfield")) {
      if (*CF < 0 || *CF > 65535)
        return error(Loc, "pfconf countfield out of range");
      CountField = *CF;
    } else if (FormV == 1) {
      int64_t Rows = fieldVal(Fields, "rows").value_or(0);
      int64_t RowLen = fieldVal(Fields, "rowlen").value_or(0);
      if (Rows < 1 || Rows > 64 || RowLen < 1 || RowLen > 64)
        return error(Loc, "pfconf rows/rowlen out of range (1-64)");
      CountField = ((Rows - 1) << 6) | (RowLen - 1);
    } else {
      int64_t Count = fieldVal(Fields, "count").value_or(0);
      if (Count < 1 || Count > 65536)
        return error(Loc, "pfconf count out of range");
      CountField = Count - 1;
    }
    if (Stream < 0 || Stream > 31 || Stride < INT32_MIN ||
        Stride > INT32_MAX)
      return error(Loc, "pfconf stream/stride out of range");
    B.imm(0, Tag); B.imm(1, Stream); B.imm(2, S1); B.imm(3, FormV);
    B.imm(4, Stride); B.imm(5, CountField); B.imm(6, Intent);
    const Form &F = *formByOpcode(DAGGER::PFCONF);
    FINISH(F, B);
  }
  if (Base == "ldesc") {
    int64_t N;
    if (parseSrc(S1, false, Short) || parseComma() || parseInt(N))
      return true;
    if (N < 1 || N > 29)
      return error(Loc, "ldesc template count out of range");
    B.imm(0, Tag); B.imm(1, S1); B.imm(2, N - 1);
    const Form &F = *formByOpcode(DAGGER::LDESC);
    FINISH(F, B);
  }
  if (Base == "rdcsr" || Base == "wrcsr") {
    Dst = dstFiber();
    if (Base == "rdcsr" && parseDst(Dst, DstPresent))
      return true;
    int64_t Csr;
    if (getLexer().is(AsmToken::Identifier)) {
      const CsrInfo *C = csrByName(getLexer().getTok().getIdentifier());
      if (!C)
        return tokError("unknown CSR name");
      Csr = C->Addr;
      getLexer().Lex();
    } else if (parseInt(Csr)) {
      return true;
    }
    if (Base == "wrcsr") {
      if (parseComma() || parseSrc(S1, false, Short))
        return true;
      B.imm(0, Tag); B.imm(1, Csr); B.imm(2, S1);
      const Form &F = *formByOpcode(DAGGER::WRCSR);
      FINISH(F, B);
    }
    B.imm(0, Tag); B.imm(1, Dst); B.imm(2, Csr);
    const Form &F = *formByOpcode(DAGGER::RDCSR);
    FINISH(F, B);
  }
  return error(Loc, Twine("unknown experimental mnemonic '") + Name + "'");
}

bool DAGGERAsmParser::parseInstruction(ParseInstructionInfo &Info,
                                       StringRef Name, SMLoc NameLoc,
                                       OperandVector &Operands) {
  // Mnemonics contain dots (brs.nz, ldop.x.w.se.guaranteed, add.32). If the
  // lexer split at a dot, rejoin while the combined name is plausible.
  std::string Full = Name.str();
  while (getLexer().is(AsmToken::Dot)) {
    AsmToken Buf[2];
    if (getLexer().peekTokens(Buf) < 2)
      break;
    if (Buf[1].isNot(AsmToken::Identifier) && Buf[1].isNot(AsmToken::Integer))
      break;
    // Only rejoin for mnemonic families that carry dot suffixes, and only
    // when the current name is not already a complete instruction that
    // takes operands starting here (operands never start with '.').
    getLexer().Lex(); // '.'
    Full += ".";
    Full += getLexer().getTok().getString().str();
    getLexer().Lex();
  }
  if (parseInstructionBody(Full, NameLoc, Operands))
    return true;
  if (getLexer().isNot(AsmToken::EndOfStatement))
    return tokError("unexpected token after instruction");
  getLexer().Lex(); // consume EndOfStatement
  return false;
}

ParseStatus DAGGERAsmParser::parseDirective(AsmToken DirectiveID) {
  if (DirectiveID.getIdentifier() != ".pfdesc")
    return ParseStatus::NoMatch;
  // .pfdesc form=<f>, stride=<s>, count=<c>|rows=<r>, rowlen=<l>,
  //         off=<o>[, intent=rfo] | valid=0 | raw=<bits>
  SmallVector<std::pair<std::string, int64_t>, 8> Fields;
  SmallVector<std::string, 2> Flags;
  if (parseKeyValues(Fields, Flags, /*Bracketed=*/false))
    return ParseStatus::Failure;
  uint64_t T;
  if (auto Raw = fieldVal(Fields, "raw")) {
    T = static_cast<uint64_t>(*Raw);
  } else if (fieldVal(Fields, "valid").value_or(1) == 0) {
    T = 0;
  } else {
    int64_t FormV = fieldVal(Fields, "form").value_or(0);
    int64_t Stride = fieldVal(Fields, "stride").value_or(0);
    int64_t Off = fieldVal(Fields, "off").value_or(0);
    int64_t Intent = fieldVal(Fields, "intent").value_or(0);
    int64_t CountField;
    if (FormV == 1) {
      int64_t Rows = fieldVal(Fields, "rows").value_or(0);
      int64_t RowLen = fieldVal(Fields, "rowlen").value_or(0);
      if (Rows < 1 || Rows > 64 || RowLen < 1 || RowLen > 64) {
        error(DirectiveID.getLoc(), ".pfdesc rows/rowlen out of range");
        return ParseStatus::Failure;
      }
      CountField = ((Rows - 1) << 6) | (RowLen - 1);
    } else {
      int64_t Count = fieldVal(Fields, "count").value_or(0);
      if (Count < 1 || Count > 4096) {
        error(DirectiveID.getLoc(), ".pfdesc count out of range");
        return ParseStatus::Failure;
      }
      CountField = Count - 1;
    }
    if (FormV < 0 || FormV >= 2 || Stride < -32768 || Stride > 32767 ||
        Off < INT32_MIN || Off > INT32_MAX) {
      error(DirectiveID.getLoc(), ".pfdesc field out of range");
      return ParseStatus::Failure;
    }
    T = (static_cast<uint64_t>(static_cast<uint32_t>(Off)) << 32) |
        (static_cast<uint64_t>(CountField) << 20) |
        (static_cast<uint64_t>(Stride & 0xFFFF) << 4) |
        (static_cast<uint64_t>(FormV) << 2) |
        (static_cast<uint64_t>(Intent & 1) << 1) | 1;
  }
  getParser().getStreamer().emitIntValue(T, 8);
  if (getLexer().isNot(AsmToken::EndOfStatement)) {
    tokError("unexpected token after .pfdesc");
    return ParseStatus::Failure;
  }
  getLexer().Lex();
  return ParseStatus::Success;
}

bool DAGGERAsmParser::matchAndEmitInstruction(SMLoc IDLoc, unsigned &Opcode,
                                              OperandVector &Operands,
                                              MCStreamer &Out,
                                              uint64_t &ErrorInfo,
                                              bool MatchingInlineAsm) {
  assert(Operands.size() == 1 && "DAGGER parser produces one operand");
  auto *Op = static_cast<InstOperand *>(Operands[0].get());
  Opcode = Op->Inst.getOpcode();
  Out.emitInstruction(Op->Inst, getSTI());
  return false;
}

} // namespace

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeDAGGERAsmParser() {
  RegisterMCAsmParser<DAGGERAsmParser> X(getTheDAGGERTarget());
}
