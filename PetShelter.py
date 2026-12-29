import cv2 as cv
import numpy as np

from pathlib import Path

base_dir=Path(__file__).resolve().parent
output_dir=base_dir/'output_images'
output_dir.mkdir(parents=True, exist_ok=True)

img=cv.imread(str(base_dir/'image'/'puppy.jpg'))

gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)

#Shape of image
print(img.shape)
print(gray.shape)

#cv.imshow('puppy',img)
#cv.imshow('puppy_gray',gray)

#Resize image
resized1=cv.resize(img,(100,100))
resized2=cv.resize(img,(300,300))
resized3=cv.resize(img,(600,600))

resized4=cv.resize(img,(500,100))

#cv.imshow('puppy_resized1',resized1)
#cv.imshow('puppy_resized2',resized2)
#cv.imshow('puppy_resized3',resized3)
#cv.imshow('puppy_resized4',resized4)

#Blur image
blur1=cv.GaussianBlur(img,(3,3),0)
blur2=cv.GaussianBlur(img,(9,9),0)
blur3=cv.GaussianBlur(img,(21,21),3)

#cv.imshow('puppy_blur1',blur1)
#cv.imshow('puppy_blur2',blur2)
#cv.imshow('puppy_blur3',blur3)

#Edge detection
edge1=cv.Canny(img,50,100)
edge2=cv.Canny(img,100,200)
edge3=cv.Canny(img,200,300)

#cv.imshow('puppy_edge1',edge1)
#cv.imshow('puppy_edge2',edge2)
#cv.imshow('puppy_edge3',edge3)

#Numpy Images
#Black image
black=np.zeros((200,200),dtype=np.uint8)

#cv.imshow('black',black)

#White image
white=np.ones((200,200),dtype=np.uint8)*255

#cv.imshow('white',white)

#Diagonal line
line=np.eye(300,dtype=np.uint8)*255

line_edge=cv.Canny(line,50,100)

cv.imshow('line',line)
cv.imshow('line_edge',line_edge)

img_output=[img,gray,resized1,resized2,resized3,resized4,blur1,blur2,blur3,edge1,edge2,edge3,black,white,line,line_edge]

for i,result in enumerate(img_output,start=1):
    cv.imwrite(str(output_dir/f'{i:02d}.jpg' ),result)

cv.waitKey(0)
cv.destroyAllWindows()
