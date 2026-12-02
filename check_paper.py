import numpy as np
W = np.array([0.10, 0.40, 0.30, 0.20])            # Table 3, G4
base = np.array([15, 5, 1, 3.]); mx = np.array([40, 50, 5, 10.])   # Table 2
cases = [  # BF, PERCLOS(frac), YF, NF, F_reported, status_reported
 (19,0.08,2,1,0.10,"Awake"),(28,0.09,5,4,0.50,"Moderate"),(17,0.14,4,7,0.28,"Mild"),
 (30,0.16,10,3,0.42,"Moderate"),(8,0.30,2,0,0.19,"Awake"),(26,0.21,5,6,0.47,"Mild"),
 (32,0.48,3,8,0.75,"Severe"),(24,0.18,4,3,0.38,"Mild"),(22,0.29,0,4,0.22,"Awake"),
 (35,0.36,1,2,0.36,"Mild"),(14,0.05,2,3,0.075,"Awake"),(45,0.27,4,7,0.63,"Moderate")]
def level(F, perclos):
    if perclos > 0.4: return "Sleeping"
    return "Awake" if F<0.25 else "Mild" if F<0.45 else "Moderate" if F<0.65 else "Severe"
print(f"{'case':>4} {'F_rep':>6} {'F_recalc':>8} {'rep_status':>10} {'rule_status(F_rep)':>18}")
bad_rule=0; bad_calc=0
for i,(bf,pc,yf,nf,Fr,st) in enumerate(cases,1):
    x = np.array([bf, pc*100, yf, nf], float)
    F = float(np.clip((x-base)/(mx-base),0,1) @ W)
    rule = level(Fr, pc)
    bad_rule += rule!=st; bad_calc += abs(F-Fr)>0.03
    print(f"{i:>4} {Fr:>6.3f} {F:>8.3f} {st:>10} {rule:>18}", "  <-- status != Algorithm 2" if rule!=st else "")
print("status disagrees with Algorithm 2 thresholds:", bad_rule, "/ 12;  |F_recalc-F_reported|>0.03:", bad_calc, "/ 12")
# Table 8 sanity
print("Table 8:", round(84/87*100,1), round((125-119)/125*100,1) , round(79/86*100,1), round(119/125*100,1))
