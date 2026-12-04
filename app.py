"""AquaMind AI backend. One prediction engine serves both Farmer and Expert modes.
ALL groundwater/rain history here is SYNTHETIC DEMO DATA (clearly labelled in the UI).
Replace load_history() with CGWB / India-WRIS data for real use."""
import os, json, math, csv, io, datetime as dt, urllib.request
import numpy as np
from flask import Flask, jsonify, request, Response
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

app = Flask(__name__, static_folder="static", static_url_path="")
SHARE = [.01,.01,.01,.02,.04,.14,.22,.22,.17,.10,.04,.02]  # monthly rain share (monsoon)
# id, name, state, lat, lon, aquifer, base depth m, annual rain mm, extraction, recharge factor
L = [("hyd","Hyderabad","Telangana",17.38,78.48,"Granite (hard rock)",14,800,1.15,.8),
("med","Medak","Telangana",18.05,78.26,"Granite (hard rock)",12,850,1.1,.8),
("nal","Nalgonda","Telangana",17.05,79.27,"Granite (hard rock)",18,750,1.3,.8),
("mbn","Mahbubnagar","Telangana",16.74,77.99,"Granite (hard rock)",16,700,1.2,.8),
("wgl","Warangal","Telangana",17.97,79.59,"Granite (hard rock)",11,950,1.1,.8),
("atp","Anantapur","Andhra Pradesh",14.68,77.60,"Granite (hard rock)",24,550,.95,.9),
("knl","Kurnool","Andhra Pradesh",15.83,78.04,"Limestone / shale",18,650,1.1,.9),
("gnt","Guntur","Andhra Pradesh",16.31,80.44,"Alluvium",9,900,1.9,1.2),
("vja","Vijayawada","Andhra Pradesh",16.51,80.65,"Alluvium",6,1000,2.1,1.2),
("jai","Jaipur","Rajasthan",26.91,75.79,"Alluvium",32,650,1.25,1.1),
("ldh","Ludhiana","Punjab",30.90,75.86,"Alluvium",20,700,1.35,1.2),
("nsk","Nashik","Maharashtra",19.99,73.79,"Basalt (Deccan trap)",13,750,1.0,.8)]
SY = {"Granite":.02,"Alluvium":.12,"Basalt":.03,"Limestone":.05}
LOC = {x[0]:dict(id=x[0],name=x[1],state=x[2],lat=x[3],lon=x[4],aquifer=x[5],base=x[6],rain=x[7],ext=x[8],rf=x[9]) for x in L}
START = dt.date(2017,1,1); NM = 119  # history Jan-2017 .. Nov-2026

def ext_m(l,m): return l["ext"]*.38*(1+.5*math.cos(2*math.pi*(m-3)/12))
def feats(d1,d2,r,r2,e,m,rf): return [d1,d1-d2,r,r2,e,math.sin(2*math.pi*m/12),math.cos(2*math.pi*m/12),rf]
def month_of(i): return (START.month-1+i)%12
def label(i): y=START.year+(START.month-1+i)//12; return f"{y}-{month_of(i)+1:02d}"

def load_history():  # DEMO: synthetic. Swap with real data loader.
    rng=np.random.default_rng(42); H={}
    for k,l in LOC.items():
        d=[float(l["base"])]; rain=[]; ex=[]
        for i in range(NM):
            m=month_of(i); mean=l["rain"]*SHARE[m]
            r=float(rng.gamma(4,mean/4)) if mean else 0.; e=ext_m(l,m)*rng.normal(1,.05)
            rain.append(r); ex.append(e)
            d.append(float(np.clip(d[-1]+e-l["rf"]*.0075*r+rng.normal(0,.12),2,45)))
        H[k]=dict(depth=d[1:],rain=rain,ext=ex)
    return H
DATA=load_history()

def build(ids,lo,hi):
    X,y=[],[]
    for k in ids:
        h=DATA[k]; rf=LOC[k]["rf"]
        for t in range(max(lo,3),hi):
            d=h["depth"]; X.append(feats(d[t-1],d[t-2],h["rain"][t],h["rain"][t-1]+h["rain"][t-2],h["ext"][t],month_of(t),rf)); y.append(d[t]-d[t-1])
    return np.array(X),np.array(y)
def mk(): return GradientBoostingRegressor(n_estimators=250,max_depth=3,learning_rate=.05,random_state=1)
ids=list(LOC); Xa,ya=build(ids,0,NM); MODEL=mk().fit(Xa,ya)
Xt,yt=build(ids,0,NM-24); Xv,yv=build(ids,NM-24,NM); EVAL=mk().fit(Xt,yt); pv=EVAL.predict(Xv)
dprev=Xv[:,0]
METRICS=dict(model="GradientBoostingRegressor (predicts monthly change in depth)",train_rows=int(len(yt)),test_rows=int(len(yv)),
 test_window="last 24 months, held out",delta_mae_m=float(mean_absolute_error(yv,pv)),delta_r2=float(r2_score(yv,pv)),
 depth_mae_m=float(mean_absolute_error(dprev+yv,dprev+pv)),persistence_depth_mae_m=float(mean_absolute_error(dprev+yv,dprev)),
 features=dict(zip(["prev_depth","prev_change","rain","rain_prev2","extraction","month_sin","month_cos","aquifer_recharge"],[round(float(v),3) for v in MODEL.feature_importances_])),
 note="Trained on SYNTHETIC demo data. Scores show the pipeline works, NOT real-world accuracy.")
RMSE=float(np.sqrt(np.mean((yv-pv)**2)))

def classify(d): return "Low" if d<10 else "Moderate" if d<20 else "High" if d<30 else "Critical"
def clim(l,m): return l["rain"]*SHARE[m]

def forecast(k,n=12,rm=1.,em=1.):
    l=LOC[k]; h=DATA[k]; d1,d2=h["depth"][-1],h["depth"][-2]; r1,r2=h["rain"][-1],h["rain"][-2]; out=[]
    for s in range(1,n+1):
        i=NM-1+s; m=month_of(i); r=clim(l,m)*rm; e=ext_m(l,m)*em
        d=float(np.clip(d1+MODEL.predict([feats(d1,d2,r,r1+r2,e,m,l["rf"])])[0],2,45))
        out.append(dict(date=label(i),depth=round(d,2),band=round(RMSE*math.sqrt(s)*1.5+.05,2),rain=round(r,1)))
        d2,d1,r2,r1=d1,d,r1,r
    return out

CROPS={"rice":("🌾",70,"Rice","వరి","धान"),"cotton":("☁️",35,"Cotton","పత్తి","कपास"),"maize":("🌽",30,"Maize","మొక్కజొన్న","मक्का"),
"groundnut":("🥜",28,"Groundnut","వేరుశెనగ","मूंगफली"),"chilli":("🌶️",30,"Chilli","మిరప","मिर्च"),"tomato":("🍅",32,"Tomato","టమాటా","टमाटर"),
"wheat":("🌿",25,"Wheat","గోధుమ","गेहूं"),"sugarcane":("🎋",50,"Sugarcane","చెరకు","गन्ना")}
LI={"en":0,"te":1,"hi":2}
def cname(c,lang): return CROPS[c][2+{"en":0,"te":1,"hi":2}[lang]]
RW={"en":dict(Low="Safe",Moderate="Be careful",High="Danger",Critical="Very high danger"),
"te":dict(Low="సురక్షితం",Moderate="జాగ్రత్త",High="ప్రమాదం",Critical="తీవ్ర ప్రమాదం"),
"hi":dict(Low="सुरक्षित",Moderate="सावधानी",High="ख़तरा",Critical="बहुत ख़तरा")}
T={"en":dict(status="{loc}: groundwater is about {d:.0f} metres deep. Level: {risk}.",trend="In the next 3 months it may go to about {d3:.0f} metres ({dir}).",
 worse="getting deeper - worse",better="coming up - better",same="about the same",
 irr_yes="Irrigate today: about {mm:.0f} mm of water this week for {crop}, split into {n} turns.",irr_skip="No irrigation needed this week for {crop}. Expected rain covers the need.",
 h_irr="💧 Irrigate today",h_skip="✅ No irrigation needed",
 why_rain="Why: normal rain this month is about {r:.0f} mm; about {e:.0f} mm of it reaches the crop.",why_need="{crop} needs about {need:.0f} mm of water per week.",
 save="Groundwater is low, so save water: use drip and irrigate early morning or evening.",ok="Groundwater is fine, but do not waste water.",
 warn_crop="{crop} uses a lot of water. Water risk is high here, so consider a crop that needs less water.",
 caveat="This is an estimate from DEMO data and average rain - not live weather or your borewell reading. Please check your borewell and the local forecast.",
 pick="Please choose your district first.",nodata="I do not have information about that. I can only answer about groundwater, irrigation, rain and crops for the listed districts."),
"te":dict(status="{loc}: భూగర్భ జలం సుమారు {d:.0f} మీటర్ల లోతులో ఉంది. స్థాయి: {risk}.",trend="రాబోయే 3 నెలల్లో సుమారు {d3:.0f} మీటర్లకు మారవచ్చు ({dir}).",
 worse="మరింత లోతుకు - ప్రమాదం",better="పైకి వస్తోంది - మెరుగు",same="దాదాపు అదే",
 irr_yes="ఈ రోజు నీరు పెట్టండి: {crop} కోసం ఈ వారం సుమారు {mm:.0f} మి.మీ నీరు, {n} సార్లుగా విభజించి.",irr_skip="ఈ వారం {crop}కు నీరు పెట్టాల్సిన అవసరం లేదు. వర్షం సరిపోతుంది.",
 h_irr="💧 ఈ రోజు నీరు పెట్టండి",h_skip="✅ నీరు అవసరం లేదు",
 why_rain="కారణం: ఈ నెల సాధారణ వర్షం సుమారు {r:.0f} మి.మీ; అందులో సుమారు {e:.0f} మి.మీ పంటకు అందుతుంది.",why_need="{crop}కు వారానికి సుమారు {need:.0f} మి.మీ నీరు కావాలి.",
 save="భూగర్భ జలం తక్కువగా ఉంది, నీటిని ఆదా చేయండి: బిందు సేద్యం వాడండి, ఉదయం లేదా సాయంత్రం నీరు పెట్టండి.",ok="భూగర్భ జలం బాగుంది, అయినా నీటిని వృథా చేయకండి.",
 warn_crop="{crop} ఎక్కువ నీరు తీసుకునే పంట. ఇక్కడ నీటి ప్రమాదం ఎక్కువ కాబట్టి తక్కువ నీరు అవసరమయ్యే పంటను పరిశీలించండి.",
 caveat="ఇది డెమో డేటా మరియు సగటు వర్షం ఆధారంగా ఇచ్చిన అంచనా; ప్రత్యక్ష వాతావరణం లేదా మీ బోరు కొలత కాదు. మీ బోరు మరియు స్థానిక వాతావరణ సూచన చూడండి.",
 pick="దయచేసి ముందు మీ జిల్లాను ఎంచుకోండి.",nodata="దాని గురించి నా దగ్గర సమాచారం లేదు. జాబితాలోని జిల్లాల భూగర్భ జలం, నీటిపారుదల, వర్షం, పంటల గురించి మాత్రమే చెప్పగలను."),
"hi":dict(status="{loc}: भूजल लगभग {d:.0f} मीटर गहराई पर है। स्तर: {risk}।",trend="अगले 3 महीनों में यह लगभग {d3:.0f} मीटर हो सकता है ({dir})।",
 worse="और गहरा - ख़तरा",better="ऊपर आ रहा - बेहतर",same="लगभग वैसा ही",
 irr_yes="आज सिंचाई करें: {crop} के लिए इस सप्ताह लगभग {mm:.0f} मिमी पानी, {n} बार में बाँटकर।",irr_skip="इस सप्ताह {crop} को सिंचाई की ज़रूरत नहीं। बारिश काफ़ी है।",
 h_irr="💧 आज सिंचाई करें",h_skip="✅ सिंचाई की ज़रूरत नहीं",
 why_rain="कारण: इस महीने सामान्य बारिश लगभग {r:.0f} मिमी है; इसमें से लगभग {e:.0f} मिमी फसल तक पहुँचती है।",why_need="{crop} को हर सप्ताह लगभग {need:.0f} मिमी पानी चाहिए।",
 save="भूजल कम है, पानी बचाएँ: ड्रिप सिंचाई अपनाएँ, सुबह या शाम को पानी दें।",ok="भूजल ठीक है, फिर भी पानी बर्बाद न करें।",
 warn_crop="{crop} ज़्यादा पानी लेने वाली फसल है। यहाँ जल-ख़तरा ज़्यादा है, इसलिए कम पानी वाली फसल पर विचार करें।",
 caveat="यह डेमो डेटा और औसत बारिश पर आधारित अनुमान है; लाइव मौसम या आपके बोरवेल की माप नहीं। अपना बोरवेल और स्थानीय मौसम पूर्वानुमान देखें।",
 pick="कृपया पहले अपना ज़िला चुनें।",nodata="इस बारे में मेरे पास जानकारी नहीं है। मैं सूचीबद्ध ज़िलों के भूजल, सिंचाई, बारिश और फसलों के बारे में ही बता सकता हूँ।")}

def lang_of(): 
    x=(request.values.get("lang") or (request.json or {}).get("lang") if request.is_json else request.values.get("lang")) or "en"
    return x if x in T else "en"

def core(k,crop,lang):
    l=LOC[k]; t=T[lang]; fc=forecast(k,3); cur=DATA[k]["depth"][-1]; risk=classify(cur); d3=fc[-1]["depth"]
    dr="worse" if d3-cur>.4 else "better" if d3-cur<-.4 else "same"
    m=dt.date.today().month-1; r=clim(l,m); eff=.7*r/4.3; need=CROPS[crop][1]; mm=max(0,need-eff)
    act="irrigate" if mm>=5 else "skip"; n=max(1,math.ceil(mm/25))
    lines=[t["status"].format(loc=l["name"],d=cur,risk=RW[lang][risk]),t["trend"].format(d3=d3,dir=t[dr]),
      t["why_need"].format(crop=cname(crop,lang),need=need),t["why_rain"].format(r=r,e=eff),
      (t["irr_yes"].format(crop=cname(crop,lang),mm=mm,n=n) if act=="irrigate" else t["irr_skip"].format(crop=cname(crop,lang)))]
    lines.append(t["save"] if risk in("High","Critical") else t["ok"])
    if risk in("High","Critical") and need>=50: lines.append(t["warn_crop"].format(crop=cname(crop,lang)))
    return dict(loc=l["name"],risk=risk,risk_label=RW[lang][risk],depth=round(cur,1),action=act,headline=t["h_irr" if act=="irrigate" else "h_skip"],
      weekly_mm=round(mm,1),sessions=n,lines=lines,caveat=t["caveat"],trend3=dr,depth3=d3)

@app.get("/api/locations")
def locations():
    return jsonify([dict(id=k,name=l["name"],state=l["state"],lat=l["lat"],lon=l["lon"],depth=round(DATA[k]["depth"][-1],1),risk=classify(DATA[k]["depth"][-1])) for k,l in LOC.items()]+[])
@app.get("/api/crops")
def crops(): return jsonify([dict(id=c,icon=v[0],need_mm_week=v[1],en=v[2],te=v[3],hi=v[4]) for c,v in CROPS.items()])
@app.get("/api/farmer")
def farmer():
    k=request.args.get("loc"); c=request.args.get("crop","rice"); lang=request.args.get("lang","en"); lang=lang if lang in T else "en"
    if k not in LOC or c not in CROPS: return jsonify(error=T[lang]["pick"]),400
    return jsonify(core(k,c,lang))

def alerts(k,fc):
    cur=DATA[k]["depth"][-1]; a=[]; c0=classify(cur)
    for f in fc:
        if classify(f["depth"])!=c0 and f["depth"]>cur: a.append(dict(level="warn",text=f"Projected to move from {c0} to {classify(f['depth'])} risk by {f['date']} ({f['depth']} m)."));break
    ch=fc[-1]["depth"]-cur
    if ch>1.5: a.append(dict(level="warn",text=f"Water table projected to drop {ch:.1f} m over 12 months."))
    if c0 in("High","Critical"): a.append(dict(level="danger",text=f"Current risk is {c0}: restrict extraction, prefer drip irrigation."))
    a.append(dict(level="info",text="All values come from SYNTHETIC DEMO data. Live weather is not connected."))
    return a
def rain_anom(k):
    l=LOC[k]; h=DATA[k]["rain"]; idx=range(NM-3,NM); a=sum(h[i] for i in idx); n=sum(clim(l,month_of(i)) for i in idx)
    return None if n<5 else round((a/n-1)*100)
def agents(k,crop):
    l=LOC[k]; fc=forecast(k,12); cur=DATA[k]["depth"][-1]; an=rain_anom(k); ch=fc[-1]["depth"]-cur; risk=classify(cur)
    c=core(k,crop,"en")
    ag=[dict(agent="Groundwater Agent",out=f"Depth {cur:.1f} m ({risk}); 12-month projection {fc[-1]['depth']} m ({ch:+.1f} m); aquifer: {l['aquifer']}."),
        dict(agent="Weather Agent",out=("Last-3-month rain vs demo normal: "+(f"{an:+d}%" if an is not None else "n/a (dry season)")+". Live forecast unavailable - using monthly averages.")),
        dict(agent="Crop Advisor Agent",out=f"{CROPS[crop][2]} needs ~{CROPS[crop][1]} mm/week; advised extra irrigation ~{c['weekly_mm']} mm this week in {c['sessions']} turn(s)."),
        dict(agent="Risk Assessment Agent",out=f"Overall: {risk}. "+("Reduce pumping and shift to low-water crops." if risk in("High","Critical") else "Maintain efficient irrigation and monitor monthly."))]
    key=os.environ.get("ANTHROPIC_API_KEY"); mode="rule-based"
    if key:
        try:
            body=json.dumps(dict(model="claude-sonnet-5-5",max_tokens=300,messages=[dict(role="user",content="Summarise in 3 sentences for an irrigation planner, using only these agent findings:\n"+"\n".join(a["agent"]+": "+a["out"] for a in ag))])).encode()
            rq=urllib.request.Request("https://api.anthropic.com/v1/messages",body,{"x-api-key":key,"anthropic-version":"2023-06-01","content-type":"application/json"})
            ag.append(dict(agent="LLM Synthesiser",out=json.load(urllib.request.urlopen(rq,timeout=15))["content"][0]["text"])); mode="llm+rules"
        except Exception as e: ag.append(dict(agent="LLM Synthesiser",out=f"unavailable ({type(e).__name__}); rule-based result above is used."))
    return ag,mode

@app.get("/api/expert")
def expert():
    k=request.args.get("loc"); crop=request.args.get("crop","rice")
    if k not in LOC: return jsonify(error="unknown location"),400
    l=LOC[k]; h=DATA[k]; fc=forecast(k,12); cur=h["depth"][-1]; ag,mode=agents(k,crop)
    sy=next(v for n,v in SY.items() if n in l["aquifer"])
    return jsonify(loc=l,kpis=dict(depth=round(cur,1),risk=classify(cur),score=round(min(100,cur/40*100)),proj12=fc[-1]["depth"],change12=round(fc[-1]["depth"]-cur,2),rain_anomaly_pct=rain_anom(k)),
      history=dict(dates=[label(i) for i in range(NM)],depth=[round(v,2) for v in h["depth"]],rain=[round(v,1) for v in h["rain"]]),forecast=fc,alerts=alerts(k,fc),
      agents=ag,agent_mode=mode,aquifer=dict(type=l["aquifer"],specific_yield=sy,storage_change_12m_mm=round(-(fc[-1]["depth"]-cur)*sy*1000),recharge_factor=l["rf"]),
      recommendation=core(k,crop,"en"),data_label="SYNTHETIC DEMO DATA")
@app.get("/api/metrics")
def metrics(): return jsonify(METRICS)
@app.get("/api/whatif")
def whatif():
    k=request.args.get("loc"); 
    if k not in LOC: return jsonify(error="unknown location"),400
    rm=1+float(request.args.get("rain",0))/100; em=1+float(request.args.get("irr",0))/100
    b=forecast(k,12); s=forecast(k,12,rm,em)
    return jsonify(dates=[x["date"] for x in b],baseline=[x["depth"] for x in b],scenario=[x["depth"] for x in s],delta12=round(s[-1]["depth"]-b[-1]["depth"],2),
      risk_base=classify(b[-1]["depth"]),risk_scen=classify(s[-1]["depth"]))

KW=dict(irr=["irrigat","water my","నీరు పెట్ట","తడి","నీటిపారుదల","సिंचाई","सिंचाई","पटवन","पानी दे"],rain=["rain","వర్ష","बारिश","बरसात"],
 crop=["crop","పంట","फसल","need"],gw=["groundwater","borewell","bore","water level","భూగర్భ","బోరు","నీరు","నీళ్","भूजल","बोरवेल","पानी","level","safe"])
@app.post("/api/assistant")
def assistant():
    j=request.get_json(force=True); lang=j.get("lang","en"); lang=lang if lang in T else "en"; t=T[lang]; k=j.get("loc"); crop=j.get("crop","rice"); q=(j.get("q") or "").lower()
    if k not in LOC: return jsonify(answer=t["pick"],source="rules")
    if crop not in CROPS: crop="rice"
    c=core(k,crop,lang); has=lambda n:any(w in q for w in KW[n])
    if has("irr"): parts=[c["headline"]]+c["lines"][2:5]
    elif has("rain"): parts=[c["lines"][3]]
    elif has("crop"): parts=c["lines"][2:3]+c["lines"][5:]
    elif has("gw"): parts=c["lines"][:2]+c["lines"][5:6]
    else: return jsonify(answer=t["nodata"],source="rules")
    return jsonify(answer=" ".join(parts)+" "+t["caveat"],source="rules (same engine as dashboard)")
@app.get("/api/report")
def report():
    k=request.args.get("loc"); crop=request.args.get("crop","rice"); fmt=request.args.get("fmt","txt")
    if k not in LOC: return jsonify(error="unknown location"),400
    l=LOC[k]; fc=forecast(k,12); c=core(k,crop,"en"); ag,_=agents(k,crop)
    if fmt=="csv":
        o=io.StringIO(); w=csv.writer(o); w.writerow(["date","type","depth_m","band_m","rain_mm"])
        for i in range(NM-36,NM): w.writerow([label(i),"history(DEMO)",round(DATA[k]["depth"][i],2),"",round(DATA[k]["rain"][i],1)])
        for f in fc: w.writerow([f["date"],"forecast",f["depth"],f["band"],f["rain"]])
        return Response(o.getvalue(),mimetype="text/csv",headers={"Content-Disposition":f"attachment; filename=aquamind_{k}.csv"})
    txt=[f"AquaMind AI report - {l['name']}, {l['state']}  ({dt.date.today()})","NOTE: based on SYNTHETIC DEMO data","",
     f"Depth: {c['depth']} m  Risk: {c['risk']}","12-month projection: "+f"{fc[-1]['depth']} m","",f"Crop: {CROPS[crop][2]}"]+c["lines"]+["","Alerts:"]+["- "+a["text"] for a in alerts(k,fc)]+["","Agents:"]+[f"- {a['agent']}: {a['out']}" for a in ag]
    return Response("\n".join(txt),mimetype="text/plain",headers={"Content-Disposition":f"attachment; filename=aquamind_{k}.txt"})
@app.get("/")
def index(): return app.send_static_file("index.html")
if __name__=="__main__": app.run(host="0.0.0.0",port=int(os.environ.get("PORT",5000)))
