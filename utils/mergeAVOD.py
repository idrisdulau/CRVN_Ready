import os
import cv2
import sys
import tqdm

def writeIMG(arr, writePath, imgName):
    os.makedirs(writePath, exist_ok=True)
    cv2.imwrite(os.path.join(writePath,imgName), arr)

def main(argv):
    assert(len(argv) == 5)
    veinsPath, arteriesPath, odPath, outputPath = argv[1:5]

    for imgName in tqdm.tqdm(sorted(os.listdir(veinsPath))):      
        veins = cv2.imread(os.path.join(veinsPath,imgName), cv2.IMREAD_UNCHANGED)
        arteries = cv2.imread(os.path.join(arteriesPath,imgName), cv2.IMREAD_UNCHANGED)
        od = cv2.imread(os.path.join(odPath,imgName), cv2.IMREAD_UNCHANGED)
        
        green = veins & arteries
        blue = veins - green
        red = arteries - green
        green = green | od

        avo = cv2.merge((blue,green,red))
        writeIMG(avo, outputPath, imgName)

if __name__ == '__main__':
    main(sys.argv)
