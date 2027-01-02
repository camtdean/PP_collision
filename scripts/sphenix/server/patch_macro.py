#!/usr/bin/env python3
"""
patch_macro.py: sPHENIX's standard detectors/sPHENIX/Fun4All_G4_sPHENIX.C (macros commit 661f781, as TPCpp-10M, or a
current one, known by its TRACKING::polyseed) to Fun4All_TPCpp.C: Pythia8 minimum-bias pp at 200 GeV with the Detroit
tune and sPHENIX's pp beam parameters instead of the single-particle gun, the tracking detectors only (OFF: what is
switched off), and SpacepointDumper after the reconstruction (its output file: the macro's outputFile).
A current macro also gets: the poly seeder (TRACKING::polyseed), the vertex distribution of 661f781 (BEAM), and
TpcClusterizer's clusters, dumped before the poly seeder replaces them.
The random seed is $TPCPP_SEED when set, else sPHENIX's default (/dev/urandom).

    python3 patch_macro.py <Fun4All_G4_sPHENIX.C> <Fun4All_TPCpp.C> [--pp_mode]

--pp_mode: with TRACKING::pp_mode, sPHENIX's setting for pp (the macro's default is off): silicon and TPC tracks are
joined without a match in z, and the trackers are read out 7 us longer. Macro 661f781 only.

Every edit must match the source exactly once, else nothing is written.
"""
import sys

# the calorimeters, the magnet's material (the field stays), the forward detectors and what needs them; BLACKHOLE stays
# on: a particle leaving the trackers is stopped there, instead of curling back through where the calorimeters were
OFF = ("CEMC", "HCALIN", "MAGNET", "HCALOUT", "EPD", "BEAMLINE", "ZDC", "CENTRALITY")
EDITS = [
    ("int Fun4All_G4_sPHENIX(", "int Fun4All_TPCpp("),
    ("recoConsts *rc = recoConsts::instance();",
     "recoConsts *rc = recoConsts::instance();\n"
     "  if (getenv(\"TPCPP_SEED\")) rc->set_IntFlag(\"RANDOMSEED\", std::stoi(getenv(\"TPCPP_SEED\")));"),
    ("Input::SIMPLE = true;", "Input::SIMPLE = false;"),
    ("// Input::BEAM_CONFIGURATION = Input::AA_COLLISION;", "Input::BEAM_CONFIGURATION = Input::pp_COLLISION;"),
    ("#include <fun4all/Fun4AllDstOutputManager.h>",
     "#include <fun4all/Fun4AllDstOutputManager.h>\n"
     "#include <spacepointdumper/SpacepointDumper.h>\n"
     "R__LOAD_LIBRARY(libspacepointdumper.so)"),
    ("Enable::JETS = (Enable::GLOBAL_RECO || Enable::GLOBAL_FASTSIM) && true;", "Enable::JETS = false;"),
    *((f"Enable::{name} = true;", f"Enable::{name} = false;") for name in OFF),
]
DETROIT = "std::string(getenv(\"CALIBRATIONROOT\")) + \"/Generators/phpythia8_detroit_minBias.cfg\";"
DUMPER = "se->registerSubsystem(new SpacepointDumper(\"SpacepointDumper\", outputFile));\n  "
EDITS_661F781 = [
    ("// Input::PYTHIA8 = true;", f"Input::PYTHIA8 = true;\n  PYTHIA8::config_file = {DETROIT}"),
    ("se->run(nEvents);", DUMPER + "se->run(nEvents);"),
]
# 661f781's vertex distribution, in cm and ns: the widths in x, y, z, t (the mean is 0); the current macros have
# the measured beam spot, mean (-0.07, 0.141) cm and width 16 cm in z
BEAM = "120e-4, 120e-4, 10, 20 / 29.9792"
APPLY_BEAM = "Input::ApplysPHENIXBeamParameter(INPUTGENERATOR::Pythia8);"
MICROMEGAS = "if (Enable::MICROMEGAS_CLUSTER) Micromegas_Clustering();"
EDITS_CURRENT = [
    ("// Input::PYTHIA8 = true;",
     f"Input::PYTHIA8 = true;\n  PYTHIA8::config_file[0] = {DETROIT}\n  TRACKING::polyseed = true;"),
    (APPLY_BEAM,
     APPLY_BEAM + "\n    for (auto *generator : INPUTGENERATOR::Pythia8)\n    {\n"
     f"      generator->set_vertex_distribution_width({BEAM});\n"
     "      generator->set_vertex_distribution_mean(0, 0, 0, 0);\n    }"),
    (MICROMEGAS, "TPC_Clustering();\n  " + DUMPER + MICROMEGAS),
    *((f"Enable::{name} = true;", f"Enable::{name} = false;") for name in ("CHIMNEY", "CHIMNEY_DOORS")),
]
PP_MODE = ("// TRACKING::pp_mode = true;", "TRACKING::pp_mode = true;")


def main():
    source, target = sys.argv[1:3]
    text = open(source).read()
    current, pp_mode = "TRACKING::polyseed" in text, "--pp_mode" in sys.argv[3:]
    if current and pp_mode:
        sys.exit("--pp_mode: only for macros 661f781 (now TRACKING::streaming_mode)")
    edits = EDITS + (EDITS_CURRENT if current else EDITS_661F781) + [PP_MODE] * pp_mode
    missing = [old for old, _ in edits if text.count(old) != 1]
    if missing:
        sys.exit(f"{source}: expected exactly one of each: {missing}")
    for old, new in edits:
        text = text.replace(old, new)
    open(target, "w").write(text)
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
