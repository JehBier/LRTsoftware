import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

image = cv2.imread("images/crop_test1.png")
print("image shape:", image.shape)

#ROI
x,y,w,h = 50,50,300,80
#digit_region = image[y:y+h, x:x+w]

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.resize(gray,None,fx=3,fy=3, interpolation=cv2.INTER_LINEAR)
#thresh = cv2.adaptivethreshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
thresh = cv2.adaptiveThreshold(
    gray, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11, 2
)
custom_config = r'--oem 3 --psm 8'
thresh = cv2.bitwise_not(thresh)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
thresh = cv2.dilate(thresh, kernel, iterations=1)
text = pytesseract.image_to_string(thresh)

digits = ''.join(filter(str.isdigit, text))
first_six=digits[:6]

print("OCR output: ", text)
cv2.imwrite("images/debug.png", thresh)
