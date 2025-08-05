import os
import cv2
import sys
import tqdm
import numpy

MINAREA = 2000

def circularAspectRatio(odImg, imgName, threshold):
    contours, _ = cv2.findContours(odImg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspectRatio = h/float(w)
        if aspectRatio >= threshold:
            return False
    return True

def drawCircle(odImg, color, radius):
    contours, _ = cv2.findContours(odImg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        raise "no contour found"
    elif len(contours) > 1:
        raise "more than one CC found"

    x, y, w, h = cv2.boundingRect(contours[0])
    centerX = x + w // 2
    centerY = y + h // 2

    if radius=="dynamic":
        radius = min(w, h) // 2 # Half the minimum side of the bounding box
    elif radius=="fixed":
        # standard diameter(2000 µm), shrink rate, µm:pix ratio 
        radius = round(1000/(1408/1024*9.59)) # 76

    mask = numpy.zeros_like(odImg)
    mask = cv2.circle(mask, (centerX, centerY), radius, color, -1)

    return mask

def getStats(areaList):
    minList = min(areaList)
    maxList = max(areaList)
    avgList = sum(areaList)/len(areaList)
    print(minList, avgList, maxList)

def centerBandFocus(odImg):
    odImg = cv2.rectangle(odImg, (0,0) ,(1024,256), (0), -1) #top
    odImg = cv2.rectangle(odImg, (0,768) ,(1024,1024), (0), -1) #bot
    odImg = cv2.rectangle(odImg, (0,0) ,(100,1024), (0), -1) #left
    odImg = cv2.rectangle(odImg, (924,0) ,(1024,1024), (0), -1) #right
    return odImg

def main(argv):
    odPath, outputTargetPath, radius = argv[1:4]
    assert(radius=="fixed" or radius=="dynamic")
    
    detectedcpt = 0
    blackcpt = 0

    for imgName in tqdm.tqdm(os.listdir(odPath)):
        odImg = cv2.imread(os.path.join(odPath,imgName), cv2.IMREAD_UNCHANGED)
        black = numpy.zeros_like(odImg)

        odImg = centerBandFocus(odImg)
        odImg = cv2.morphologyEx(odImg, cv2.MORPH_CLOSE, numpy.ones((20,20)))

        numLabels, labels, stats, centroids = cv2.connectedComponentsWithStats(odImg.astype(numpy.uint8), connectivity=8)

        if numLabels < 2:
            output = black
        else:
            areasLabels = [(s[cv2.CC_STAT_AREA], label) for label, s in enumerate(stats)]
            areasLabels = areasLabels[1:]
            areasLabels = [t for t in areasLabels if t[0] > MINAREA]
            areasLabels.sort(key=lambda x: x[0], reverse=True)

            for area, label in areasLabels:
                subImage = numpy.where(labels == label, 255, 0).astype(numpy.uint8)
                if circularAspectRatio(subImage, imgName, 3):
                    output = drawCircle(subImage, 255, radius)   
                    break
                else:
                    output = black  
            
            if areasLabels == [] or numpy.sum(output) == 0:
                output = black

        output = numpy.where(output==0,0,255).astype(numpy.uint8)  

        if numpy.sum(output) == 0:
            blackcpt+=1
        else:
            detectedcpt+=1

        cv2.imwrite(os.path.join(outputTargetPath,imgName), output)

    print("od not found:",blackcpt, "| od detected:",detectedcpt)          

if __name__ == '__main__':
    main(sys.argv)
