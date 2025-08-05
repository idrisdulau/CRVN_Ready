import os
import cv2
import torch 
from utils.dataAugmentation import *

class imageToTensor(torch.utils.data.Dataset):
    
    def __init__(self, input, target, colorMode, daMode):
        super(imageToTensor, self).__init__()
        self.sourceDir, self.targetDir, self.colorMode, self.daMode = input, target, colorMode, daMode
        self.sourceValidItems, self.targetValidItems = imageToTensor.validCouples(input, target)
        self.length = len(self.sourceValidItems)

    def __getitem__(self, index):
        sourceItem = self.sourceValidItems[index]
        sourcePath = self.sourceDir.replace(" ", "")
        sourceFile = os.path.join(sourcePath, sourceItem)
        sourceImage = colorTransform(sourceFile, self.colorMode)
        
        targetItem = self.targetValidItems[index]
        targetPath = self.targetDir.replace(" ", "")
        targetFile = os.path.join(targetPath, targetItem)
        targetImage = cv2.imread(targetFile, cv2.IMREAD_UNCHANGED)    

        sourceTensor, targetTensor = callTransforms(sourceImage, targetImage, self.daMode)
       
        if self.colorMode == "AVO":
            black = torch.zeros((1,1024,1024))
            targetTensor = torch.cat((black, targetTensor), dim=0)

        return [sourceTensor, targetTensor, sourceItem]
        
    def __len__(self):
        return self.length

    def validCouples(input, target):
        _, extension = os.path.splitext(os.listdir(input)[0])

        sourceList = os.listdir(input)
        sourceIdxList = []
        for i in range (len(sourceList)):
            idx, _ = os.path.splitext(sourceList[i])
            sourceIdxList.append(int(idx))
        sourceIdxList.sort() 

        targetList = os.listdir(target)
        targetIdxList = []
        for i in range (len(targetList)):
            idx, _ = os.path.splitext(targetList[i])
            targetIdxList.append(int(idx))
        targetIdxList.sort() 

        notBothIdxList = []
        for i in range (len(sourceIdxList)-1):
            if sourceIdxList[i] not in targetIdxList:
                notBothIdxList.append(i)
        for i in range (len(targetIdxList)-1):
            if targetIdxList[i] not in sourceIdxList:
                notBothIdxList.append(i)

        itemToExclude = [str(item)+extension for item in notBothIdxList]
        sourceList.sort()
        sourceValidItems = [item for item in sourceList if item not in itemToExclude]
        targetList.sort()
        targetValidItems = [item for item in targetList if item not in itemToExclude]
        return sourceValidItems, targetValidItems
