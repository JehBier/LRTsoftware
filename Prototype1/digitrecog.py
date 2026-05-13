import cv2
import easyocr
import os
import numpy as np

reader = easyocr.Reader(['en'])

def process_mileage(img_name, is_hubo=True):
    img_path = os.path.join('images', img_name)
    img = cv2.imread(img_path)
    
    if img is None:
        print(f"Error: Could not find {img_path}")
        return
    
    # preprocessing pipeline 
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    if is_hubo:
        # 3. inversion
        inverted = cv2.bitwise_not(gray)
        
        # 4. adaptive thresholding 
        thresh = cv2.adaptiveThreshold(
            inverted, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # 5. blur to smooth edges (mayb can remove)
        blurred = cv2.GaussianBlur(thresh, (3,3), 0)

        # 6. slice (sweetspot 82% for this test)
        h, w = blurred.shape
        processed = blurred[0:h, 0:int(w * 0.82)] 
    else:
        processed = gray

    # debug
    debug_name = f"debug_{img_name}"
    debug_path = os.path.join('images', debug_name)
    cv2.imwrite(debug_path, processed)

    results = reader.readtext(processed, detail=0, allowlist='0123456789')
    
    full_string = "".join(results).strip()
    
    print(f"--- Processing: {img_name} ---")
    print(f"Raw OCR Output: {full_string}")
    
    # force 6 digits
    if len(full_string) >= 6:
        final_mileage = full_string[:6] 
        print(f"Verified Mileage: {final_mileage} km")
    else:
        print(f"Verified Mileage: {full_string} km (Partial read)")
    print("-" * 30)

process_mileage('control.png', is_hubo=False)
process_mileage('crop_test1.png', is_hubo=True)