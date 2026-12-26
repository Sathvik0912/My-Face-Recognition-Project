import os
import cv2
import numpy as np
import insightface

# --- PATHS ---
DATA_PATH = r"dataset path here....."  # dataset folder with multiple images
TEST_IMAGE_PATH = r"img path here ......"  # single test image

# --- PARAMETERS ---
THRESHOLD = 0.36          # match threshold
MIN_CONFIDENCE = 0.1      # minimum detection confidence

# --- LOAD MODEL ---
print("🔄 Loading InsightFace model...")
face_model = insightface.app.FaceAnalysis(name='buffalo_s', allowed_modules=['detection', 'recognition'])
face_model.prepare(ctx_id=0, det_size=(480, 480))
print("✅ Model loaded.\n")

# --- LOAD TEST IMAGE ---
print("🧩 Loading test face image...")
test_img = cv2.imread(TEST_IMAGE_PATH)
if test_img is None:
    raise ValueError(f"❌ Could not read test image: {TEST_IMAGE_PATH}")

test_faces = face_model.get(test_img)
if not test_faces:
    raise ValueError("❌ No face detected in the test image.")

# Use first detected face from test image
test_embedding = test_faces[0].normed_embedding
test_embedding = test_embedding / np.linalg.norm(test_embedding)
print("✅ Test face embedding extracted.\n")

# --- COMPARE WITH DATASET ---
print("📂 Scanning dataset for matches...\n")

matched_images = []
total_scanned = 0
total_with_faces = 0
total_without_faces = 0

for idx, file in enumerate(os.listdir(DATA_PATH)):
    img_path = os.path.join(DATA_PATH, file)
    image = cv2.imread(img_path)
    if image is None:
        print(f"⚠️ Skipping unreadable file: {file}")
        continue

    total_scanned += 1
    faces = face_model.get(image)

    if not faces:
        total_without_faces += 1
        continue

    total_with_faces += 1
    match_found = False

    for face in faces:
        if face.det_score < MIN_CONFIDENCE:
            continue

        embedding = face.normed_embedding / np.linalg.norm(face.normed_embedding)
        similarity = np.dot(test_embedding, embedding)

        if similarity >= THRESHOLD:
            accuracy = (similarity + 1) / 2 * 100  # convert -1→1 cosine to 0→100%
            matched_images.append((file, accuracy))
            print(f"✅ Match found in {file} ({accuracy:.2f}% similarity)")
            match_found = True
            break  # one match per image is enough

    if not match_found:
        print(f"❌ No match in {file}")

# --- SUMMARY ---
print("\n--- SUMMARY ---")
print(f"📸 Total images scanned: {total_scanned}")
print(f"🧠 Total matches found: {len(matched_images)}")
print(f"🚫 Total with no matches: {total_scanned - len(matched_images)}")
print(f"😶 Total images without detectable faces: {total_without_faces}")

if matched_images:
    print("\n--- MATCHED IMAGES ---")
    for name, score in matched_images:
        print(f"{name} — {score:.2f}% similarity")
else:
    print("\n❌ No match found for the test face in dataset.")

print("\n✅ Matching complete.")
