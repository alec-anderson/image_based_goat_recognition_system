"""Legacy YOLO annotation viewer (Escape advances to the next image)."""
import argparse
from pathlib import Path
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    import cv2
    import numpy as np

    from glob import glob
    from natsort import natsorted

    filenames = glob(str(args.root/'**/images/*'), recursive=True)
    #filenames = glob('desactivated/Luzignan//images/*', recursive=True)
    filenames = natsorted(filenames)

    colors = [
        (0,0,255),
        (255,0,0),
        (255,0,255),
    ]

    for i, fname in enumerate(filenames):
        img = cv2.imread(fname)
        txt = fname[:-4].replace('images', 'labels') + '.txt'

        size = np.array(img.shape[:2])
        size = np.flip(size)
        print(i, fname)

        bboxes = np.loadtxt(txt)

        if len(bboxes) > 0:
            bboxes = np.atleast_2d(bboxes)
            for bbox in bboxes:
                print(bbox)
                bbox = bbox * np.hstack([1,size,size])
                bbox = bbox.astype('int')
                c,x,y,w,h = bbox
                w,h = w//2, h//2

                cv2.rectangle(img, (x-w, y-h), (x+w, y+h), colors[c], 2)

        cv2.namedWindow('img', cv2.WINDOW_NORMAL)
        cv2.imshow('img', img)

        while cv2.waitKey() !=27:
            pass

if __name__=="__main__": main()
