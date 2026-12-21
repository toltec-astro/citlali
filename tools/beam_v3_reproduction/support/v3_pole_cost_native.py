import numpy as np

def detector_routes(apt,net):
    rows={}
    for r in net["channel_rows"]:
        uid=int(r["uid"])
        if uid in rows or int(apt[int(r["apt_row"])]["uid"])!=uid:
            raise ValueError("Duplicate scalar or misplaced UID")
        rows[uid]=dict(channel=int(r["channel"]))
    assigned=set()
    for r in net["rows"]:
        uid=int(r["uid"]); component=(r["group_id"],r["resonator_id"])
        if uid in rows or component in assigned:
            raise ValueError("Duplicate component UID or resonator")
        assigned.add(component)
        rows[uid]=dict(channel=int(r["channel"]),group=component[0],resonator=component[1])
    apt_uids=np.asarray(apt["uid"],dtype=np.int64)
    if len(rows)!=len(apt) or len(np.unique(apt_uids))!=len(apt) or set(apt_uids)!=rows.keys():
        raise ValueError("APT coverage differs from readout routing")
    det=[]
    for row in apt:
        uid=int(row["uid"])
        route=rows[uid]
        if int(row["kids_tone"])!=route["channel"]:
            raise ValueError(f"APT acquired tone differs from saved routing for UID {uid}")
        entry=dict(uid=uid,apt_flag=int(row["flag"]),**route)
        if "group" in route: entry["tone_freq"]=float(row["tone_freq"])
        det.append(entry)
    return det
