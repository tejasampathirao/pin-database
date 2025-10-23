import cv2

# load an image (make sure the path is correct)
img = cv2.imread("D:\\Me.py files\\top_top_annotated_side.png")  

if img is None:
    print("Could not load image. Check the file path.")
else:
    cv2.imshow("cap image", img)
    print("Showing cap image... press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
