# Runs the threat-to-obligation engine on the three case studies in the paper.
# Usage: python experiments/obligation_case_studies.py backend
import sys, json
sys.path.insert(0, sys.argv[1])
from datetime import datetime, timezone
from app.compliance.engine.pipeline import run_exposure_assessment
from app.compliance.engine.types import *
t=datetime(2026,11,2,9,0,tzinfo=timezone.utc)
cfg=EngineConfigInput("inferred",0.75)
def asset(cats, res):
    return AssetInput("a1","asset",tuple(cats),tuple(ResidencyInput(j,n,"estimate") for j,n in res),"confirmed","high",1.0)
cases={
 "A_DDoS_webserver": (ClassificationInput("DDoS",0.99,"model",False,False), asset(["personal_identifiers","contact_data"],[("EU",50000),("IN",20000)]), True, False),
 "B_SSH_auth": (ClassificationInput("SSH-Patator",0.97,"model",False,False), asset(["authentication_credentials","personal_identifiers"],[("EU",12000),("IN",30000)]), True, False),
 "C_Infiltration_health": (ClassificationInput("Infiltration",0.62,"model",True,False), asset(["health_data","personal_identifiers"],[("US",8000),("US-CA",3000)]), True, True),
}
for k,(c,a,pd,hd) in cases.items():
    r=run_exposure_assessment(c, IncidentContextInput(t,None,(),pd,hd),(a,),cfg)
    print("==",k,"status",r.status,"conf",round(r.overall_confidence,3),"prov",r.provisional_reasons)
    print(" techniques",[x.get('technique_id',x.get('id')) for x in r.techniques],"cats",r.exposed_categories)
    print(" obligations",[(o.rule_id if hasattr(o,'rule_id') else str(o)[:80], getattr(o,'deadline_at',None)) for o in r.obligations])
    print(" no_breach",r.no_breach_notification_trigger, r.no_breach_explanation)
    print(" trace steps",[s.step for s in r.trace])
    print(" warnings",[w.code for w in r.warnings])
