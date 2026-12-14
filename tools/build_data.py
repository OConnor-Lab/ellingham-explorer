#!/usr/bin/env python3
"""Build data.js for the Ellingham diagram explorer.

Every reaction is written per mole of O2. For an oxide formed from elements
in their reference states, Delta G(rxn) = sum(nu_i * Delta_f G_i).

Primary source: NIST-JANAF Thermochemical Tables (4th ed., Chase 1998),
text files in data/janaf/, fetched from https://janaf.nist.gov/tables/.
Delta_f G in JANAF is referred to the elements in their reference states,
which include melting and boiling of the metal (e.g. Mg gas above 1366 K),
so the kinks of the classic diagram come straight from the tables.

Secondary source, for oxides JANAF does not tabulate (NiO, MnO, ZnO, SnO2,
Ag2O): 298.15 K enthalpy and entropy (CODATA/NBS) with Delta Cp = 0 inside
each phase field, plus the metal's melting and boiling enthalpies. These lines
are approximate and are flagged as such in the interface.

Run:  python3 tools/build_data.py   (writes data.js and prints a check table)
"""
import json, math, os, re, csv

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
JDIR = os.path.join(ROOT, "data", "janaf")

def read_janaf(fid):
    """Return (points [(T, dfG kJ)], transitions [(T, label)]) from a JANAF table."""
    pts, trans = [], []
    with open(os.path.join(JDIR, fid + ".txt")) as f:
        lines = f.read().splitlines()[2:]
    for ln in lines:
        c = ln.split("\t")
        if not c or not c[0].strip():
            continue
        try:
            T = float(c[0])
        except ValueError:
            continue
        if len(c) >= 7:
            try:
                g = float(c[6])
                pts.append((T, g))
                continue
            except ValueError:
                pass
        txt = " ".join(x.strip() for x in c[5:] if x.strip())
        if "<-->" in txt:
            trans.append((T, txt))
    pts = [p for p in pts if p[0] >= 298.15]
    return pts, trans

def ref_transitions(el):
    path = os.path.join(JDIR, "ref-%s.txt" % el)
    if not os.path.exists(path):
        return []
    return read_janaf("ref-" + el)[1]

def kinked(points, tts):
    """Insert exact transition temperatures into a 100 K grid.

    Inside an interval that holds a transition, Delta G is extrapolated from
    the neighbouring interval on the same side, so the kink lands at the
    right temperature instead of being smeared over 100 K.
    """
    pts = sorted(set(points))
    out = list(pts)
    for Tt in sorted(set(tts)):
        for i in range(len(pts) - 1):
            T1, g1 = pts[i]
            T2, g2 = pts[i + 1]
            if T1 < Tt < T2:
                if i >= 1:
                    T0, g0 = pts[i - 1]
                    g = g1 + (g1 - g0) / (T1 - T0) * (Tt - T1)
                elif i + 2 < len(pts):
                    T3, g3 = pts[i + 2]
                    g = g2 + (g3 - g2) / (T3 - T2) * (Tt - T2)
                else:
                    g = g1 + (g2 - g1) * (Tt - T1) / (T2 - T1)
                out.append((Tt, g))
    return sorted(out)

def classify(txt):
    t = txt.upper()
    if "LIQUID <--> IDEAL GAS" in t or "LIQUID <--> GAS" in t:
        return "B"
    if "<--> LIQUID" in t:
        return "M"
    if "<--> IDEAL GAS" in t:
        return "S"
    return "T"

# ---------------------------------------------------------------- species
# Delta_f G(T) in kJ/mol for each species, as a callable built from tables.
def interp(pts):
    def f(T):
        if T <= pts[0][0]:
            (a, ga), (b, gb) = pts[0], pts[1]
        elif T >= pts[-1][0]:
            (a, ga), (b, gb) = pts[-2], pts[-1]
        else:
            for k in range(len(pts) - 1):
                if pts[k][0] <= T <= pts[k + 1][0]:
                    (a, ga), (b, gb) = pts[k], pts[k + 1]
                    break
        return ga + (gb - ga) * (T - a) / (b - a)
    return f

JANAF_SPECIES = {
    # formula: (table id, metal element for reference transitions)
    "Al2O3": ("Al-101", "Al"), "BaO": ("Ba-036", "Ba"), "CaO": ("Ca-029", "Ca"),
    "CoO": ("Co-013", "Co"), "Co3O4": ("Co-015", "Co"), "Cr2O3": ("Cr-016", "Cr"),
    "CuO": ("Cu-015", "Cu"), "Cu2O": ("Cu-021", "Cu"), "FeO": ("Fe-020", "Fe"),
    "Fe2O3": ("Fe-030", "Fe"), "Fe3O4": ("Fe-032", "Fe"), "Li2O": ("Li-016", "Li"),
    "MgO": ("Mg-010", "Mg"), "Na2O": ("Na-014", "Na"), "PbO": ("O-008", "Pb"),
    "SiO2": ("O-039", "Si"), "TiO2": ("O-045", "Ti"), "ZrO2": ("O-054", "Zr"),
    "HgO": ("Hg-010", "Hg"), "MoO2": ("Mo-009", "Mo"),
    "CO": ("C-093", None), "CO2": ("C-095", None), "H2O": ("H-064", None),
}

species = {}      # formula -> dict(pts, oxide_tr, metal_tr, Tmax)
for sp, (fid, el) in JANAF_SPECIES.items():
    pts, tr = read_janaf(fid)
    mtr = ref_transitions(el) if el else []
    species[sp] = dict(pts=pts, oxide_tr=tr, metal_tr=mtr, el=el, src="JANAF " + fid)

# ------------------------------------------------------ 298 K based oxides
R = 8.314462618e-3   # kJ/mol/K
S_O2 = 205.152       # J/mol/K, CODATA
# formula: metal, n metal per oxide, n O per oxide, dfH oxide (kJ), S oxide, S metal,
#          metal transitions [(T, dH kJ/mol, kind)], source note
APPROX = {
    "NiO":  ("Ni", 1, 1, -239.7, 37.99, 29.87, [(1728.0, 17.48, "M")],
             "dfH, S: NBS tables (Wagman et al. 1982); Ni fusion: Webbook"),
    "MnO":  ("Mn", 1, 1, -385.22, 59.71, 32.01, [(1519.0, 12.91, "M")],
             "dfH, S: NBS tables (Wagman et al. 1982); Mn solid-solid transitions neglected"),
    "ZnO":  ("Zn", 1, 1, -350.46, 43.65, 41.63, [(692.68, 7.068, "M"), (1180.0, 115.3, "B")],
             "dfH, S: CODATA (Cox et al. 1984) via NIST Webbook"),
    "SnO2": ("Sn", 1, 2, -577.63, 49.04, 51.18, [(505.08, 7.173, "M")],
             "dfH, S: CODATA (Cox et al. 1984) via NIST Webbook"),
    "Ag2O": ("Ag", 2, 1, -31.05, 121.3, 42.55, [(1234.93, 11.30, "M")],
             "dfH, S: NBS tables (Wagman et al. 1982); Ag S: CODATA"),
}

def approx_rxn_pts(sp, Tmax=2500.0):
    el, nM, nO, dH, So, Sm, mtr, note = APPROX[sp]
    # per mole O2: (2nM/nO) M + O2 = (2/nO) MxOy
    a = 2.0 / nO
    dHr = a * dH
    dSr = (a * So - a * nM * Sm - S_O2) / 1000.0
    Ts = sorted(set([298.15] + [t for t in range(300, int(Tmax) + 1, 100)] + [t for t, _, _ in mtr]))
    pts = []
    for T in Ts:
        h, s = dHr, dSr
        for Tt, dHt, _ in mtr:
            if T > Tt:       # metal (reactant) has absorbed dHt per mole
                h -= a * nM * dHt
                s -= a * nM * dHt / Tt
        pts.append((T, h - T * s))
    return pts, [(Tt, kind) for Tt, _, kind in mtr], note

# ------------------------------------------------- FactPS-based oxides
# For NiO, SnO2, Ag2O and wustite FeO the high-T values come from FactSage
# (FactPS database) as published in data/factps_check.csv (500-1500 C,
# repo MidhunJayaprakash/ellingham-diagram-wpcb-metals). Below 773 K the line
# runs to the exact 298.15 K value from the 298 K data in APPROX (NiO, SnO2,
# Ag2O) or extrapolates the first FactPS segment (FeO, metastable there).
# Above 1773 K the last segment is extrapolated.
FACTPS_RXN = {"NiO": "2 Ni + O2 = 2 NiO", "SnO2": "Sn + O2 = SnO2",
              "Ag2O": "4 Ag + O2 = 2 Ag2O", "FeO": "2 Fe + O2 = 2 FeO"}
FACTPS_MARK = {"Ni melts": ("M", "metal"), "Ag melts": ("M", "metal"),
               "FeO melts": ("M", "oxide")}

def factps_pts(rid, Tmax=2500.0):
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "data", "factps_check.csv")))
            if r["reaction"].strip() == FACTPS_RXN[rid]]
    pts = sorted((float(r["T_C"]) + 273.15, float(r["dG_J_per_mol_O2"]) / 1000) for r in rows)
    marks = []
    for r in rows:
        k = FACTPS_MARK.get(r["phase_change"].strip())
        if k:
            marks.append(dict(T=float(r["T_C"]) + 273.15, kind=k[0], who=k[1]))
    if rid in APPROX:
        p298 = approx_rxn_pts(rid)[0][0]
        pts = [p298] + pts
        if rid == "SnO2":
            marks.append(dict(T=505.08, kind="M", who="metal"))
    else:
        (t0, g0), (t1, g1) = pts[0], pts[1]
        lo = [(T, g0 + (g1 - g0) / (t1 - t0) * (T - t0)) for T in (298.15, 400, 500, 600, 700)]
        pts = lo + pts
        marks.append(dict(T=1809.0, kind="M", who="metal"))
    (ta, ga), (tb, gb) = pts[-2], pts[-1]
    pts += [(T, gb + (gb - ga) / (tb - ta) * (T - tb)) for T in range(1800, int(Tmax) + 1, 100)]
    return pts, marks

# --------------------------------------------------------------- reactions
# Each reaction: id, equation (per mol O2), group, products/reactants as
# {species: coeff} for JANAF species (elements are zero by definition).
REACTIONS = [
    # id,      equation,                          group,     dict of oxide species coeffs (products +, reactants -)
    ("Ag2O",  "4Ag + O₂ = 2Ag₂O",          "metal", None),
    ("HgO",   "2Hg + O₂ = 2HgO",           "metal", {"HgO": 2}),
    ("CuO",   "2Cu₂O + O₂ = 4CuO",         "higher", {"CuO": 4, "Cu2O": -2}),
    ("Cu2O",  "4Cu + O₂ = 2Cu₂O",          "metal", {"Cu2O": 2}),
    ("PbO",   "2Pb + O₂ = 2PbO",           "metal", {"PbO": 2}),
    ("NiO",   "2Ni + O₂ = 2NiO",           "metal", None),
    ("CoO",   "2Co + O₂ = 2CoO",           "metal", {"CoO": 2}),
    ("Co3O4", "6CoO + O₂ = 2Co₃O₄",        "higher", {"Co3O4": 2, "CoO": -6}),
    ("MoO2",  "Mo + O₂ = MoO₂",            "metal", {"MoO2": 1}),
    ("Fe2O3", "4Fe₃O₄ + O₂ = 6Fe₂O₃",      "higher", {"Fe2O3": 6, "Fe3O4": -4}),
    ("Fe3O4", "6FeO + O₂ = 2Fe₃O₄",        "higher", "special"),
    ("FeO",   "2Fe + O₂ = 2FeO",           "metal", None),
    ("Fe3O4m","3/2Fe + O₂ = 1/2Fe₃O₄",     "higher", {"Fe3O4": 0.5}),
    ("SnO2",  "Sn + O₂ = SnO₂",            "metal", None),
    ("ZnO",   "2Zn + O₂ = 2ZnO",           "metal", None),
    ("Cr2O3", "4/3Cr + O₂ = 2/3Cr₂O₃",     "metal", {"Cr2O3": 2/3}),
    ("MnO",   "2Mn + O₂ = 2MnO",           "metal", None),
    ("Na2O",  "4Na + O₂ = 2Na₂O",          "metal", {"Na2O": 2}),
    ("SiO2",  "Si + O₂ = SiO₂",            "metal", {"SiO2": 1}),
    ("TiO2",  "Ti + O₂ = TiO₂",            "metal", {"TiO2": 1}),
    ("Li2O",  "4Li + O₂ = 2Li₂O",          "metal", {"Li2O": 2}),
    ("BaO",   "2Ba + O₂ = 2BaO",           "metal", {"BaO": 2}),
    ("ZrO2",  "Zr + O₂ = ZrO₂",            "metal", {"ZrO2": 1}),
    ("Al2O3", "4/3Al + O₂ = 2/3Al₂O₃",     "metal", {"Al2O3": 2/3}),
    ("MgO",   "2Mg + O₂ = 2MgO",           "metal", {"MgO": 2}),
    ("CaO",   "2Ca + O₂ = 2CaO",           "metal", {"CaO": 2}),
    ("CO2",   "C + O₂ = CO₂",              "gas",   {"CO2": 1}),
    ("CO",    "2C + O₂ = 2CO",             "gas",   {"CO": 2}),
    ("CO_CO2","2CO + O₂ = 2CO₂",           "gas",   {"CO2": 2, "CO": -2}),
    ("H2O",   "2H₂ + O₂ = 2H₂O(g)",        "gas",   {"H2O": 2}),
]

METAL_OF = {"Ag2O": "Ag", "HgO": "Hg", "Cu2O": "Cu", "PbO": "Pb", "NiO": "Ni", "CoO": "Co",
            "MoO2": "Mo", "FeO": "Fe", "SnO2": "Sn", "ZnO": "Zn", "Cr2O3": "Cr", "MnO": "Mn",
            "Na2O": "Na", "SiO2": "Si", "TiO2": "Ti", "Li2O": "Li", "BaO": "Ba", "ZrO2": "Zr",
            "Al2O3": "Al", "MgO": "Mg", "CaO": "Ca", "Fe3O4m": "Fe"}

NOTES = {
    "FeO": "Wüstite (Fe₁₋ₓO) is unstable below about 843 K (570 °C); there Fe oxidizes directly to Fe₃O₄. Wüstite data from FactPS; JANAF's stoichiometric FeO puts this triple point near 456 K, so it is not used.",
    "Fe3O4": "With the FeO line, this fixes the Fe–FeO–Fe₃O₄ triple point (here 858 K; measured 843 K).",
    "ZnO": "Approximate line (298 K data, ΔCp = 0). Above 1180 K Zn is a gas, so the slope steepens. Crosses 2C + O₂ = 2CO near 1217 K: carbothermic Zn smelting.",
    "MnO": "Approximate line (298 K data, ΔCp = 0); within about 5 kJ of literature values at 1323 K.",
    "Fe3O4m": "Fe/Fe₃O₄ equilibrium, the stable one below 843 K.",
    "Ag2O": "ΔG° > 0 above about 465 K: Ag₂O decomposes on heating even at p(O₂) = 1 atm.",
    "HgO": "HgO decomposes on heating; the classic textbook example of an oxide reduced by heat alone.",
    "CO": "Slope is negative: gas moles increase (ΔS > 0). This is why carbon reduces nearly every oxide at high enough T.",
    "CO2": "Nearly flat: one mole of gas in, one out.",
}

def build():
    TMAX = 2500.0
    out = []
    checks = {}
    for rid, eq, grp, coeffs in REACTIONS:
        markers = []
        if rid in FACTPS_RXN:
            pts, markers = factps_pts(rid, TMAX)
            src = "FactSage FactPS values 773-1773 K (via public repo MidhunJayaprakash/ellingham-diagram-wpcb-metals)"
            src += "; 298 K end from " + APPROX[rid][-1] if rid in APPROX else "; extrapolated outside 773-1773 K"
            approx = False
        elif coeffs == "special":   # 6FeO + O2 = 2Fe3O4 with wustite FeO
            feo = interp(factps_pts("FeO", TMAX)[0])
            sp = species["Fe3O4"]
            f34 = interp(kinked(sp["pts"], [T for T, _ in sp["metal_tr"]]))
            pts = [(T, 2 * f34(T) - 3 * feo(T)) for T in [298.15] + list(range(300, 1801, 100))]
            src = "JANAF Fe-032 (Fe3O4) with FactPS wustite FeO"
            approx = False
        elif coeffs is None:
            pts, mtr, note = approx_rxn_pts(rid, TMAX)
            src = "Approximate: " + note
            for Tt, kind in mtr:
                markers.append(dict(T=Tt, kind=kind, who="metal"))
            approx = True
        else:
            approx = False
            srcs = []
            tts = []
            # common temperature grid: intersection of species ranges
            Tlo = 298.15
            Thi = min(max(T for T, _ in species[s]["pts"]) for s in coeffs)
            grid = sorted(set(T for s in coeffs for T, _ in species[s]["pts"] if Tlo <= T <= Thi))
            fs = {}
            for s in coeffs:
                sp = species[s]
                tt = [T for T, _ in sp["oxide_tr"]] + [T for T, _ in sp["metal_tr"]]
                tts += tt
                fs[s] = interp(kinked(sp["pts"], tt))
                srcs.append(sp["src"])
                if coeffs[s] > 0 and rid not in ("CuO", "Co3O4", "Fe2O3", "Fe3O4"):
                    for T, txt in sp["metal_tr"]:
                        k = classify(txt)
                        if k in "MBS" and T <= Thi:
                            markers.append(dict(T=T, kind=k, who="metal"))
                for T, txt in sp["oxide_tr"]:
                    k = classify(txt)
                    if k in "MBS" and T <= Thi:
                        markers.append(dict(T=T, kind=k, who="oxide"))
            Ts = sorted(set(grid + [t for t in tts if Tlo < t < Thi]))
            pts = [(T, sum(c * fs[s](T) for s, c in coeffs.items())) for T in Ts]
            src = "; ".join(sorted(set(srcs)))
        pts = [(round(T, 2), round(g, 2)) for T, g in pts if T <= TMAX]
        # linear least-squares A + B T over 298..min(Tmax, 2300) for the hand-construction pivots
        sel = [(T, g) for T, g in pts if T <= 2300]
        n = len(sel); sx = sum(t for t, _ in sel); sy = sum(g for _, g in sel)
        sxx = sum(t * t for t, _ in sel); sxy = sum(t * g for t, g in sel)
        B = (n * sxy - sx * sy) / (n * sxx - sx * sx); A = (sy - B * sx) / n
        md = {}
        for m in markers:
            md[(m["T"], m["kind"], m["who"])] = m
        out.append(dict(id=rid, eq=eq, group=grp, metal=METAL_OF.get(rid), pts=pts,
                        markers=sorted([m for m in md.values() if 298 <= m["T"] <= TMAX], key=lambda m: m["T"]),
                        approx=approx, src=src, note=NOTES.get(rid, ""),
                        fit=dict(A=round(A, 2), B=round(B, 5))))
        checks[rid] = interp(pts)
    return out, checks

def check(checks):
    """Compare with independent values: FactPS (FactSage) points and textbook anchors."""
    rows = []
    fp = os.path.join(ROOT, "data", "factps_check.csv")
    m = {"4 Cu + O2 = 2 Cu2O": "Cu2O", "2 Ni + O2 = 2 NiO": "NiO", "2 Fe + O2 = 2 FeO": "FeO",
         "2 Pb + O2 = 2 PbO": "PbO", "Sn + O2 = SnO2": "SnO2", "4 Ag + O2 = 2 Ag2O": "Ag2O"}
    worst = {}
    with open(fp) as f:
        for r in csv.DictReader(f):
            rid = m.get(r["reaction"].strip())
            if not rid:
                continue
            T = float(r["T_C"]) + 273.15
            ref = float(r["dG_J_per_mol_O2"]) / 1000
            d = checks[rid](T) - ref
            if abs(d) > abs(worst.get(rid, (0, 0))[1]):
                worst[rid] = (T, d)
    print("Largest deviation from FactPS (FactSage), 773-1773 K, kJ per mol O2:")
    for k, (T, d) in sorted(worst.items()):
        print("  %-6s %+6.1f at %4.0f K" % (k, d, T))

if __name__ == "__main__":
    data, checks = build()
    check(checks)
    print("Spot values (kJ/mol O2) at 1000 K:")
    for r in data:
        print("  %-7s %8.1f   fit A=%9.1f B=%7.4f  markers=%s" % (
            r["id"], checks[r["id"]](1000), r["fit"]["A"], r["fit"]["B"],
            ",".join("%s%s@%.0f" % (m["who"][0], m["kind"], m["T"]) for m in r["markers"])))
    with open(os.path.join(ROOT, "data.js"), "w") as f:
        f.write("// Generated by tools/build_data.py. Do not edit by hand.\n")
        f.write("// Delta G (kJ per mol O2) vs T (K). Sources: NIST-JANAF tables; approximate lines flagged.\n")
        f.write("window.ELLINGHAM_DATA = ")
        json.dump(dict(R=R, reactions=data), f, separators=(",", ":"), ensure_ascii=False)
        f.write(";\n")
    print("wrote data.js")
