"""Single-node pull worker. Run one instance per Autotrain installation."""
import json
import os
import re
import ssl
import subprocess
import time
import xml.etree.ElementTree as ET
from http.cookiejar import CookieJar
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args):
        return None


def send(client,url,body=None,method="POST",headers=None,timeout=15):
    data = None if body is None else json.dumps(body).encode()
    request = Request(url,data=data,method=method,headers={"Content-Type":"application/json",**(headers or {})})
    with client.open(request,timeout=timeout) as response:
        if method=="HEAD" and response.status!=204:
            raise ValueError("Training permission not confirmed")
        return None if response.status==204 else json.load(response)


class Node:
    def __init__(self):
        self.node = os.environ["TRAINING_NODE"]
        self.gpus = [item.strip() for item in os.environ["TRAINING_GPUS"].split(",")]
        self.projects = set(item.strip() for item in os.environ["TRAINING_PROJECTS"].split(","))
        if (not re.fullmatch("[A-Z0-9_]{1,48}",self.node) or "" in self.projects or len(set(self.gpus))!=len(self.gpus) or
                not all(re.fullmatch(r"0|[1-9]|[1-5][0-9]|6[0-3]",g) for g in self.gpus)):
            raise ValueError("Check node ID, GPU indices and project allowlist")
        self.url = os.environ["TRAINING_RELAY"].rstrip("/")
        url = urlsplit(self.url)
        if not url.hostname or url.username or not (url.scheme=="https" or url.scheme=="http" and url.hostname=="127.0.0.1"):
            raise ValueError("Remote relay requires HTTPS")
        if len(os.environ["TRAINING_KEY"])<32:
            raise ValueError("Use a unique node key of at least 32 characters")
        self.headers = {"X-Training-Node":self.node,"Authorization":"Bearer "+os.environ["TRAINING_KEY"]}
        tls = ssl.create_default_context(cafile=os.getenv("TRAINING_CA") or None)
        self.local = "http://127.0.0.1:"+str(int(os.getenv("AUTOTRAIN_PORT","3000")))+"/api/"
        self.cookies = CookieJar()
        self.client = build_opener(ProxyHandler({}),NoRedirect(),HTTPCookieProcessor(self.cookies))
        self.center = build_opener(ProxyHandler({}),NoRedirect(),HTTPSHandler(context=tls))
        self.refresh = 0
        self.auto_login = True
        self.inventory_due = 0
        mode = os.getenv("TRAINING_INVENTORY_ONLY","0")
        if mode not in ("0","1"):
            raise ValueError("TRAINING_INVENTORY_ONLY must be 0 or 1")
        self.inventory_only = mode == "1"
        self.checked = None

    def relay(self,path,data):
        return send(self.center,self.url+"/"+path,data,headers=self.headers,timeout=30)

    def api(self,path,data=None,method="POST",timeout=600):
        try:
            return send(self.client,self.local+path,data,method,timeout=timeout)
        except HTTPError as exc:
            if not self.auto_login or exc.code!=401 or path=="auth":
                raise
            self.api("auth",dict(action="login",username=os.environ["AUTOTRAIN_USER"],
                                 password=os.environ["AUTOTRAIN_PASSWORD"]),timeout=timeout)
            return send(self.client,self.local+path,data,method,timeout=timeout)

    def catalog(self):
        data = self.api("engineering-catalog",method="GET")["data"]
        data["projects"] = [p for p in data["projects"] if p["id"] in self.projects]
        for key in ("datasets","models","configs","jobs","validations","deployed"):
            data[key] = [r for r in data.get(key,[]) if r["projectId"] in self.projects]
        return data

    def inventory(self):
        try:
            result = self.api("engineering-inventory",dict(projects=sorted(self.projects),gpus=self.gpus),timeout=12)
            data = result["data"]
            if any(d["projectId"] not in self.projects for d in data["datasets"]):
                raise ValueError("Unexpected project")
            payload = dict(status="running",data=data)
            self.environments = data["environments"]
        except HTTPError as exc:
            status = {401:"denied",403:"denied",404:"unsupported"}.get(exc.code,"error")
            payload = dict(status=status)
        except OSError:
            payload = dict(status="unreachable")
        except (KeyError,TypeError,ValueError):
            payload = dict(status="error")
        self.relay("inventory",payload)
        return payload["status"]

    def capacity(self):
        jobs = self.api("training-jobs?status=running&limit=100",method="GET",timeout=15)
        if jobs["pagination"]["total"]!=len(jobs["data"]):
            raise ValueError("Incomplete running jobs")
        busy = set()
        for job in jobs["data"]:
            busy.update(job["trainingParams"]["gpuIds"].split(","))
        for val in self.api("validation-jobs?status=running",method="GET",timeout=15)["data"]:
            if not val.get("trainingJobId") or val["project"]["framework"] not in ("TorchDet","PaddleDetection"):
                busy.update(self.gpus)
                break
            job = self.api("training-jobs/"+val["trainingJobId"],method="GET",timeout=15)
            params = job["trainingParams"]
            if isinstance(params,str):
                params = json.loads(params)
            busy.update(params["gpuIds"].split(","))
        # WDDM lists desktop C+G processes even in --query-compute-apps. Use NVIDIA's
        # per-process type, not the mere presence of a desktop session.
        mapping = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],
                                          text=True,timeout=10)
        indices = {uuid.strip():index.strip() for index,uuid in (line.split(",") for line in mapping.splitlines())}
        snapshot = ET.fromstring(subprocess.check_output(["nvidia-smi","-q","-x"],timeout=15))
        cards = {}
        for device in snapshot.findall("gpu"):
            gpu = indices[device.findtext("uuid")]
            if gpu in self.gpus:
                free = int(device.findtext("fb_memory_usage/free","N/A").split()[0])
                used = int(device.findtext("fb_memory_usage/used","N/A").split()[0])
                util = int(device.findtext("utilization/gpu_util","N/A").split()[0])
                processes = device.find("processes")
                occupied = processes is None or (processes.text or "").strip()=="N/A" or any(
                    p.findtext("type") not in ("G","C+G") for p in processes.findall("process_info"))
                frameworks = [e["framework"] for e in self.environments if e["gpu"]==gpu and
                              e["framework"] in ("TorchDet","PaddleDetection") and e["pythonFound"] and e["repoFound"]]
                cards[gpu] = dict(free=free,util=util,busy=gpu in busy or occupied or used>1024,
                                  frameworks=frameworks)
        if set(cards)!=set(self.gpus):
            raise ValueError("Missing GPU")
        return cards

    def tick(self):
        if time.monotonic() >= self.inventory_due:
            self.environments = []
            if self.inventory()!="running":
                raise ValueError("Inventory unavailable")
            self.inventory_due = time.monotonic()+60
        if self.inventory_only:
            return
        # Do not claim a queued plan when the administrator has suspended training.
        self.api("engineering-round",method="HEAD",timeout=12)
        payload = dict(gpus=self.gpus)
        if time.monotonic()>=self.refresh:
            payload["catalog"] = self.catalog()
        payload["cards"] = self.capacity()
        batch = self.relay("schedule",payload)["work"]
        if "catalog" in payload:
            self.refresh = time.monotonic()+300
            print("Catalog synchronized. Authorized GPUs:",self.gpus,flush=True)
        for work in batch:
            try:
                self.step(work)
            except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as exc:
                print("GPU",work["spec"]["gpu"],type(exc).__name__,getattr(exc,"code",""),flush=True)

    def step(self,work):
        spec,ticket = work["spec"],work["ticket"]
        name,gpu,project = spec["name"],spec["gpu"],spec["projectId"]
        if (project not in self.projects or gpu not in self.gpus or
                not re.fullmatch(r"cycle_[a-f0-9]{32}_([1-9]|10)",name)):
            self.relay("report",dict(ticket=ticket,state="failed",detail="Node policy mismatch"))
            return
        try:
            row = self.api("engineering-round",spec)
            phase = row["state"]
            report = dict(ticket=ticket,state=phase)
            if phase=="complete":
                report.update(job=row["job"],validation=row["evaluation"])
                self.refresh = 0
            elif phase not in ("new","pending","running","evaluate","evaluating"):
                report.update(state="failed",detail="Inspect local job: "+str(phase)[:80])
            if phase in ("new","pending") and spec.get("source") and self.checked!=name:
                link = spec["source"]
                proof = self.api("engineering-link",dict(projectId=project,set=link["set"],datasetId=spec["dataset"]["id"]))
                if any(proof.get(k)!=v for k,v in link.items()):
                    report.update(state="failed",detail="Annotation or dataset changed")
                else:
                    self.checked = name
        except HTTPError as exc:
            if exc.code not in (400,403,404,409,422):
                raise
            self.relay("report",dict(ticket=ticket,state="failed",detail=f"Local preflight HTTP {exc.code}"))
            return
        if report["state"] in ("new","pending","evaluate"):
            card = self.capacity()[gpu]
            if (card["busy"] or card["util"]>10 or card["free"]<work["minFreeMiB"]
                    or spec["framework"] not in card["frameworks"]):
                print("Waiting for GPU",gpu,flush=True)
                return
        if not self.relay("report",report).get("grant"):
            return
        print(name,phase,flush=True)
        if phase=="new":
            self.api("training-jobs",dict(name=name,projectId=project,modelId=spec["model"]["id"],
                     datasetId=spec["dataset"]["id"],configId=spec["config"]["id"],gpuIds=gpu,doEval=True))
        elif phase=="pending":
            self.api("training-jobs/"+row["id"],dict(status="running"),"PUT")
        elif phase=="evaluate":
            self.api("validation-jobs",dict(name=name+"_eval",projectId=project,type=row["kind"],
                     trainingJobId=row["id"],runImmediately=True,configPath=row["configPath"],weightsPath=row["weightsPath"]))


if __name__=="__main__":
    node = Node()
    while True:
        try:
            node.tick()
        except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as exc:
            print(type(exc).__name__,getattr(exc,"code","offline"),flush=True)
        time.sleep(10)
