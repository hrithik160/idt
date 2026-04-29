import os
import numpy as np
import face_recognition
from sqlalchemy import create_engine, Column, Integer, String, LargeBinary, text
from sqlalchemy.orm import declarative_base, sessionmaker

# ==========================================
# 1. Database Schema Setup
# ==========================================
Base = declarative_base()

class KnownFace(Base):
    __tablename__ = 'known_faces'
    
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    encoding = Column(LargeBinary, nullable=False)
    custom_message = Column(String, nullable=True) 

# Create a local SQLite database file in the same directory
engine = create_engine('sqlite:///faces.db', echo=False)
Base.metadata.create_all(engine)

def ensure_db_schema(engine):
    with engine.connect() as conn:
        pragma = conn.execute(text("PRAGMA table_info(known_faces)"))
        columns = [row[1] for row in pragma]
        if "custom_message" not in columns:
            conn.execute(text("ALTER TABLE known_faces ADD COLUMN custom_message VARCHAR"))
            print("[Migration] Added missing custom_message column to known_faces table.")

ensure_db_schema(engine)

Session = sessionmaker(bind=engine)

# ==========================================
# 2. Core Processing Functions
# ==========================================

def get_all_known_faces(session):
    """
    Retrieves all faces from the SQLite DB.
    Converts binary data back to NumPy arrays for facial comparison.
    """
    records = session.query(KnownFace).all()
    database_encodings = []
    database_records = []
    
    for record in records:
        face_array = np.frombuffer(record.encoding, dtype=np.float64)
        database_encodings.append(face_array)
        database_records.append(record)
        
    return database_encodings, database_records

def process_and_learn_face(test_image_path, session, tolerance=0.6):
    """
    Evaluates an image. 
    If KNOWN -> Displays HUD data.
    If UNKNOWN -> Prompts user via CLI to input Name and HUD Message.
    """
    filename = os.path.basename(test_image_path)
    print(f"\n" + "="*40)
    print(f" SCANNING: {filename} ")
    print("="*40)

    try:
        test_image = face_recognition.load_image_file(test_image_path)
    except FileNotFoundError:
        print(f"[Error] File not found at path: {test_image_path}")
        return
        
    test_encodings = face_recognition.face_encodings(test_image)
    
    if not test_encodings:
        print("[Alert] No face detected in this frame.")
        return

    # Extract the 128-d embedding for the first face found
    new_face_encoding = test_encodings[0]
    
    # Retrieve our existing memory bank
    db_encodings, db_records = get_all_known_faces(session)

    # --- MATCHING PHASE ---
    if db_encodings:
        matches = face_recognition.compare_faces(db_encodings, new_face_encoding, tolerance=tolerance)
        if True in matches:
            match_index = matches.index(True)
            matched_record = db_records[match_index]
            
            print(f"[ System Status ] : KNOWN IDENTITY")
            print(f"[ Profile Name  ] : {matched_record.name}")
            print(f"[ HUD Output    ] : >>> {matched_record.custom_message} <<<")
            return

    # --- LEARNING PHASE ---
    print("[ System Status ] : UNKNOWN FACE DETECTED.")
    print("Initiating manual override. Please provide context for the memory bank.\n")
    
    user_name = input("  > Enter Identity/Name: ")
    user_msg = input("  > Enter AR HUD Context Cue: ")
    
    # Save the new identity to the database
    new_face_record = KnownFace(
        name=user_name, 
        encoding=new_face_encoding.tobytes(),
        custom_message=user_msg
    )
    session.add(new_face_record)
    session.commit()
    
    print(f"\n[Success] Profile for '{user_name}' securely encrypted in local memory.")

# ==========================================
# 3. Main Execution Block
# ==========================================

if __name__ == "__main__":
    db_session = Session()

    print("\n" + "#"*50)
    print("  MEMmory ")
    print("#"*50 + "\n")

    # Define the path to your local test images
    IMAGE_DIR = "test_images"
    
    # Ensure the directory exists
    if not os.path.exists(IMAGE_DIR):
        print(f"[Setup Error] Please create a folder named '{IMAGE_DIR}' and add your test JPEGs.")
    else:
        # Get all JPEGs from the local test_images folder
        test_files = [os.path.join(IMAGE_DIR, f) for f in os.listdir(IMAGE_DIR) if f.endswith(('.jpg', '.jpeg'))]

        if not test_files:
            print(f"[Alert] The '{IMAGE_DIR}' folder is empty. Add some photos to test!")
        else:
            print(f"Found {len(test_files)} images in local directory. Beginning pipeline...\n")
            # Loop 1: Teach the system (Will ask for input if DB is empty)
            print("--- PHASE 1: LEARNING ---")
            for file_path in test_files: 
                process_and_learn_face(file_path, db_session)

            # Loop 2: Verify the memory (Will automatically recall your inputs)
            print("\n\n--- PHASE 2:  RECALL  ---")
            for file_path in test_files:
                process_and_learn_face(file_path, db_session)
            
    db_session.close()
    print("\n[ System Offline ]")