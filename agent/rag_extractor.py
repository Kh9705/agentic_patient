import os
import json
try:
    import chromadb
except ImportError:
    print("ERROR: chromadb not installed. Run: pip install chromadb")
    raise

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("ERROR: sentence_transformers not installed. Run: pip install sentence-transformers")
    raise

from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

TEXT_MODEL = "llama-3.1-8b-instant"

# ──────────────────────────────────────────────
# EMBEDDING MODEL
# Converts text to numbers representing meaning
# Free, runs locally, no API needed
# ──────────────────────────────────────────────
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded!")

# ──────────────────────────────────────────────
# CHROMADB CLIENT
# Vector database that stores and searches chunks
# Runs locally, no external service needed
# ──────────────────────────────────────────────
chroma_client = chromadb.Client()


# ──────────────────────────────────────────────
# STEP 1: CHUNKING
# Split large PDF text into smaller overlapping pieces
# Overlap ensures we don't lose context at boundaries
# ──────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Splits text into overlapping chunks.
    
    Example with chunk_size=10, overlap=2:
    "hello world foo bar" →
    ["hello world", "ld foo bar"]
    
    Overlap of 50 chars means context is never
    lost at chunk boundaries.
    """
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        if chunk.strip():  # skip empty chunks
            chunks.append({
                "text": chunk,
                "start": start,
                "end": end
            })
        
        start += chunk_size - overlap
    
    return chunks


# ──────────────────────────────────────────────
# STEP 2: BUILD VECTOR DATABASE
# Embeds all chunks and stores in ChromaDB
# Done once per patient
# ──────────────────────────────────────────────
def build_vector_db(patient_id: str, full_text: str) -> chromadb.Collection:
    """
    Takes full PDF text, chunks it, embeds each chunk,
    stores everything in ChromaDB collection.
    
    Returns the collection ready for querying.
    """
    print(f"\nBuilding RAG vector database for {patient_id}...")
    
    # create a fresh collection for this patient
    collection_name = f"patient_{patient_id.replace('-', '_')}"
    
    # delete if exists (fresh run)
    try:
        chroma_client.delete_collection(collection_name)
    except:
        pass
    
    collection = chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}  # cosine similarity for medical text
    )
    
    # chunk the text
    chunks = chunk_text(full_text)
    print(f"Created {len(chunks)} chunks from {len(full_text)} chars")
    
    # embed all chunks at once (batch is faster)
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts).tolist()
    
    # store in chromadb
    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )
    
    print(f"Vector database ready — {len(chunks)} chunks indexed")
    return collection


# ──────────────────────────────────────────────
# STEP 3: RETRIEVE RELEVANT CHUNKS
# Given a query, finds most similar chunks
# This is the RAG "retrieval" step
# ──────────────────────────────────────────────
def retrieve_chunks(collection: chromadb.Collection, 
                   query: str, 
                   n_results: int = 5) -> str:
    """
    Searches vector database for chunks most
    relevant to the query.
    
    Returns combined text of top N chunks.
    Uses semantic similarity — finds meaning
    not just keyword matches.
    
    Example:
    Query: "drug allergies reactions"
    Finds: "no known drug reactions NKA" 
    Even though exact words don't match!
    """
    # embed the query
    query_embedding = embedder.encode([query]).tolist()
    
    # search chromadb
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(n_results, collection.count())
    )
    
    # combine retrieved chunks
    chunks = results["documents"][0]
    combined = "\n\n---\n\n".join(chunks)
    
    return combined


# ──────────────────────────────────────────────
# STEP 4: EXTRACT WITH JSON SCHEMA
# LLM extracts structured data from relevant chunks
# JSON schema ensures consistent output
# ──────────────────────────────────────────────
def extract_with_schema(relevant_text: str, 
                        section: str, 
                        schema: dict) -> dict:
    """
    Sends relevant chunks to LLM with a JSON schema.
    LLM fills in the schema from the text.
    
    Returns structured dict — never free text.
    
    STRICT no-fabrication rules enforced in prompt.
    """
    system_prompt = """You are a clinical data extractor.
Extract information from clinical notes and return ONLY valid JSON.

STRICT RULES — never break these:
1. ONLY extract what is explicitly written in the text
2. NEVER invent, guess, or assume any clinical fact  
3. If a field is not found → use exactly: "MISSING"
4. If mentioned as pending/awaited → use: "PENDING: [details]"
5. If two parts contradict → use: "CONFLICT: [value1] vs [value2]"
6. Use exact terms from the text
7. Return ONLY the JSON object, no explanation"""

    user_prompt = f"""Extract {section} from these clinical notes.

Return this exact JSON schema:
{json.dumps(schema, indent=2)}

CLINICAL NOTES (most relevant sections):
{relevant_text}

Return ONLY valid JSON matching the schema above."""

    # call LLM with retry
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=TEXT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=1000,
                temperature=0.1
            )
            
            result = response.choices[0].message.content.strip()
            
            # clean and parse JSON
            clean = result.replace("```json", "").replace("```", "").strip()
            return json.loads(clean)
            
        except json.JSONDecodeError:
            if attempt == 2:
                # return schema with MISSING values if parsing fails
                return {k: "MISSING" for k in schema.keys()}
        except Exception as e:
            if attempt == 2:
                return {k: f"EXTRACTION_FAILED: {str(e)}" for k in schema.keys()}
            import time
            time.sleep(2)

    return {k: "MISSING" for k in schema.keys()}


# ──────────────────────────────────────────────
# SECTION SCHEMAS
# Defines exactly what to extract per section
# JSON schema = structured guaranteed output
# ──────────────────────────────────────────────
SECTION_SCHEMAS = {
    "demographics": {
        "patient_name": "MISSING",
        "age": "MISSING", 
        "sex": "MISSING",
        "mrn": "MISSING",
        "ward": "MISSING"
    },
    "dates": {
        "admission_date": "MISSING",
        "discharge_date": "MISSING",
        "review_date": "MISSING"
    },
    "diagnoses": {
        "principal_diagnosis": "MISSING",
        "secondary_diagnoses": [],
        "notes": "MISSING"
    },
    "hospital_course": {
        "presenting_complaint": "MISSING",
        "investigations": "MISSING",
        "treatment": "MISSING",
        "response": "MISSING",
        "discharge_circumstances": "MISSING"
    },
    "procedures": {
        "procedures_list": [],
        "notes": "MISSING"
    },
    "allergies": {
        "allergies": "MISSING",
        "notes": "MISSING"
    },
    "pending_results": {
        "pending_items": [],
        "notes": "MISSING"
    },
    "followup": {
        "review_date": "MISSING",
        "instructions": "MISSING",
        "warning_signs": "MISSING"
    },
    "discharge_condition": {
        "condition": "MISSING",
        "notes": "MISSING"
    },
    "medications": {
        "admission_meds": [],
        "discharge_meds": [],
        "notes": "MISSING"
    }
}

# ──────────────────────────────────────────────
# SECTION QUERIES
# What to search for in vector DB per section
# Multiple queries = better retrieval
# ──────────────────────────────────────────────
SECTION_QUERIES = {
    "demographics": "patient name age sex MRN ward bed number",
    "dates": "admission date discharge date review date",
    "diagnoses": "diagnosis principal secondary assessment impression",
    "hospital_course": "hospital course presented admitted treated investigations",
    "procedures": "procedure cannulation catheter USG imaging intervention",
    "allergies": "allergy allergic drug reaction NKA no known allergies",
    "pending_results": "pending awaited awaiting report sent culture",
    "followup": "follow up review advice discharge instructions return",
    "discharge_condition": "condition discharge stable improved hemodynamically",
    "medications": "medication tablet injection drug dose frequency"
}


# ──────────────────────────────────────────────
# MAIN RAG EXTRACTION FUNCTION
# Called by agent instead of old extract_section
# ──────────────────────────────────────────────
def rag_extract_section(collection: chromadb.Collection,
                        section: str) -> dict:
    """
    Full RAG pipeline for one section:
    1. Get query for this section
    2. Retrieve relevant chunks from vector DB
    3. Extract with JSON schema
    4. Return structured result
    """
    query = SECTION_QUERIES.get(section, section)
    schema = SECTION_SCHEMAS.get(section, {"value": "MISSING"})
    
    # retrieve relevant chunks
    relevant_text = retrieve_chunks(collection, query, n_results=5)
    
    # extract with schema
    result = extract_with_schema(relevant_text, section, schema)
    
    return result