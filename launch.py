import os
import cv2
import subprocess

##############################

DB = "_fundus"
DIR = "models"
GPU = 0

############################## --- PRED | VAVnets --- ##############################  

for MD,target,modelLocation in [
    ("VESSELS","vessels",os.path.join(DIR,"vessels.pt")),
    ("VEINS","veins",os.path.join(DIR,"veins.pt")),
    ("ARTERIES","arteries",os.path.join(DIR,"arteries.pt")),
    ("OD","od",os.path.join(DIR,"od.pt"))    
    ]:
    savePath = os.path.join("pred",target)
    print("savePath:", savePath)
    os.makedirs(savePath, exist_ok=True)
    subprocess.run([
        "python3", os.path.join("_run","predict.py"),\
        "--input        ",   DB,\
        "--output       ",   savePath,\
        "--kernelWidth  ",   "1024",\
        "--kernelHeight ",   "1024",\
        "--colorMode    ",   "RGB",\
        "--daMode       ",   "noDA",\
        "--modelType    ",   MD,\
        "--modelLocation",   modelLocation,\
        "--gpu          ",   str(GPU)
    ])

################################# --- CLEAN OD --- ################################# 

savePath = os.path.join("clean", "od")
os.makedirs(savePath, exist_ok=True)
subprocess.run([
    "python3", os.path.join("utils","cleanOD.py"),\
        os.path.join("pred","od"),\
        savePath,\
        "fixed"
])


################################## --- COLOR --- ################################### 

savePath = os.path.join("steps")
os.makedirs(savePath, exist_ok=True)
subprocess.run([
    "python3", os.path.join("utils","color.py"),\
        os.path.join("pred","vessels"),\
        os.path.join("pred","veins"),\
        os.path.join("pred","arteries"),\
        os.path.join("clean","od"),\
        savePath,\
        "V2"
])

######################## --- SPLIT + GF + VNR-AV + MERGE --- ####################### 

mode = "Basic"
subprocess.run(["python3", os.path.join("utils","split.py"),\
    os.path.join("steps","final"),\
    os.path.join("steps","arteriesSplit"),\
    os.path.join("steps","veinsSplit"),\
    mode
])

for target in ["veinsSplit","arteriesSplit"]:
    savePath = os.path.join("steps",target+"GF")
    os.makedirs(savePath, exist_ok=True)
    subprocess.run([
        "python3", os.path.join("utils","gapFillingAV.py"),\
            os.path.join("steps",target),\
            savePath
    ])

for target in ["veinsSplitGF","arteriesSplitGF"]:
    savePath = os.path.join("clean",target.split("SplitGF")[0])
    os.makedirs(savePath, exist_ok=True)
    subprocess.run([
        "python3", os.path.join("utils","VNRAVv2.py"),\
            os.path.join("steps",target),\
            os.path.join("clean","od"),\
            savePath
    ])

savePath = os.path.join("clean","AVO")
os.makedirs(savePath, exist_ok=True)
subprocess.run([
    "python3", os.path.join("utils","mergeAVOD.py"),\
        os.path.join("clean","veins"),\
        os.path.join("clean","arteries"),\
        os.path.join("clean","od"),\
        savePath
])

################################# --- MEASURES--- ################################## 

subprocess.run([
    "python3", os.path.join("utils","measurements.py"), \
    os.path.join("clean","arteries"),\
    os.path.join("clean","veins"),\
    os.path.join("clean","od"), \
    os.path.join("clean","measures.csv")
    ])

##############################

for imgName in os.listdir(DB):
    name, ext = imgName.split(".")
    fundus = cv2.imread(os.path.join(DB,imgName), cv2.IMREAD_UNCHANGED)
    avo = cv2.imread(os.path.join("clean","AVO",name+".png"), cv2.IMREAD_UNCHANGED)
    cv2.imshow("<-- fundus : finalRGB -->", cv2.hconcat([fundus,avo]))
    cv2.waitKey(0)

