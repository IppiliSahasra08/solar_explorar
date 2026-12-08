# ☀️ Solar Explorar — AI-Powered Rooftop Solar Intelligence

> An integrated solar exploration platform combining **deep-learning-based rooftop segmentation**, **geospatial solar analysis**, and a **Retrieval-Augmented Generation (RAG) assistant** to make rooftop solar assessment and solar-domain knowledge more accessible.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [System Architecture](#system-architecture)
4. [Rooftop Segmentation Using U-Net](#rooftop-segmentation-using-u-net)
5. [Five-Model Ensemble](#five-model-ensemble)
6. [Solar Exploration Application](#solar-exploration-application)
7. [Solar Knowledge Assistant — RAG](#solar-knowledge-assistant--rag)
8. [RAG Evaluation and Results](#rag-evaluation-and-results)
9. [Technology Stack](#technology-stack)
10. [Repository Structure](#repository-structure)
11. [Getting Started](#getting-started)
12. [Running the Application](#running-the-application)
13. [API Endpoints](#api-endpoints)
14. [Testing](#testing)
15. [Limitations and Future Improvements](#limitations-and-future-improvements)
16. [Contributors](#contributors)

---

## Project Overview

Solar Explorar is a multi-component solar intelligence project designed to bridge the gap between identifying suitable rooftops for solar installations and understanding the technical knowledge behind solar energy systems.

Assessing rooftop solar potential involves more than simply identifying a building. It requires understanding the available rooftop area, estimating how much of that area can accommodate solar panels, and interpreting technical information about photovoltaic systems, energy generation, and installation requirements.

Solar Explorar approaches this problem through three complementary components:

- **Computer Vision:** A U-Net-based semantic segmentation model identifies rooftop regions from aerial or satellite imagery.
- **Geospatial Solar Analysis:** A web application combines rooftop segmentation with location-based satellite imagery and solar potential calculations.
- **Retrieval-Augmented Generation:** A solar-domain knowledge assistant retrieves information from reference documents and generates context-grounded answers using an LLM.

The project has evolved from a rooftop segmentation and solar exploration prototype into a broader system that also incorporates an engineered RAG pipeline, evaluation workflows, and a modular LangChain architecture.

### Project Objectives

- Detect rooftop regions from aerial and satellite images.
- Estimate usable rooftop area and approximate solar installation capacity.
- Provide a location-based interface for exploring potential solar installations.
- Make solar energy information accessible through natural-language questions.
- Generate answers grounded in retrieved reference material rather than relying entirely on the language model's parametric knowledge.
- Evaluate retrieval and generation quality using a structured evaluation dataset.

---

## Key Features

| Component | Features |
|---|---|
| Rooftop Segmentation | U-Net with ResNet34 encoder, image preprocessing, augmentation, binary mask prediction |
| Model Validation | Five-fold model training/verification workflow and five-model ensemble inference |
| Solar Analysis | Roof coverage, estimated area, panel count, capacity, annual energy and environmental estimates |
| Geospatial Integration | Address lookup, coordinates, satellite imagery and Mapbox integration |
| RAG Assistant | Document ingestion, semantic retrieval, cross-encoder reranking and Gemini generation |
| Evaluation | RAGAS metrics, answerable/unanswerable questions, baseline comparison |
| Backend | FastAPI endpoints for segmentation, geocoding, satellite retrieval and RAG interaction |
| Testing | Unit tests for configuration, schemas, retrieval, providers, generation and API behavior |

---

## System Architecture

Solar Explorar consists of three major workflows.

```text
                       SOLAR EXPLORAR
                              |
             +----------------+----------------+
             |                |                |
       COMPUTER VISION   SOLAR EXPLORATION    RAG ASSISTANT
             |                |                |
       Aerial/Satellite   User Location       Solar Documents
           Images          / Address               |
             |                |                Ingestion
       Image Preprocessing    |                    |
             |           Satellite Imagery    Text Chunking
       U-Net Segmentation     |                    |
             |           Rooftop Detection    Embeddings
       Five-Model Ensemble    |                    |
             |           Roof Area Estimate   ChromaDB
       Binary Mask            |                    |
             |           Solar Potential       Vector Retrieval
       Rooftop Coverage       |                    |
             |           Solar Metrics         Cross-Encoder
             |                |                 Reranking
             |                |                    |
             |                |               Gemini LLM
             |                |                    |
             +----------------+------------- Grounded Answer
```

The segmentation and solar-analysis components operate on image and location inputs, while the RAG assistant operates on a separate solar-domain document corpus. Together, they provide both visual/geospatial analysis and access to supporting solar knowledge.

---

## Rooftop Segmentation Using U-Net

The computer vision component focuses on identifying rooftop regions from aerial imagery through binary semantic segmentation.

### Model Architecture

The project uses **U-Net with a ResNet34 encoder**, implemented using `segmentation-models-pytorch`.

- Encoder: ResNet34
- Encoder initialization: ImageNet pretrained weights during the original training workflow
- Input channels: 3 (RGB)
- Output channels: 1
- Task: Binary rooftop segmentation

U-Net is suitable for this task because it combines encoder-based feature extraction with decoder-based spatial reconstruction. Its skip connections preserve spatial information that is important for identifying rooftop boundaries.

### Training Workflow

The training pipeline includes:

1. Loading aerial images and their corresponding binary masks.
2. Resizing images and masks to 256 × 256.
3. Applying data augmentation.
4. Converting images and masks into tensors.
5. Training the segmentation network.
6. Saving model weights for inference.

### Preprocessing and Augmentation

The original training pipeline uses Albumentations:

| Operation | Purpose |
|---|---|
| Resize (256 × 256) | Standardize input dimensions |
| Horizontal Flip | Increase orientation variation |
| Vertical Flip | Improve spatial robustness |
| Random Rotate 90° | Introduce rotational variation |
| Normalize | Prepare image tensors |
| ToTensorV2 | Convert inputs into PyTorch tensors |

### Training Configuration

The original training script includes:

| Parameter | Configuration |
|---|---|
| Model | U-Net |
| Encoder | ResNet34 |
| Loss Function | BCEWithLogitsLoss |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Batch Size | 4 |
| Epochs | 100 |
| Input Resolution | 256 × 256 |

The repository also contains a fine-tuning workflow and fold-specific checkpoints.

### Dataset Organization

The segmentation dataset is organized into corresponding image and mask directories.

```text
model_implementation/
│
├── images/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
│
├── masks/
│   ├── img_001.png
│   ├── img_002.png
│   └── ...
│
├── raw_images/
├── testing/
└── ...
```

Each input image is paired with its corresponding segmentation mask. The masks represent the rooftop regions used as segmentation labels.

### Example Dataset Images

**Input aerial image**

![Aerial rooftop image](model_implementation/images/img_001.jpg)

**Corresponding segmentation mask**

![Rooftop segmentation ground-truth mask](model_implementation/masks/img_001.png)

*These are examples from the repository's image and mask directories. They illustrate the training data format, not a measured model prediction.*

---

## Five-Model Ensemble

To improve prediction robustness, the project uses five fold-specific U-Net checkpoints during ensemble inference.

The model checkpoints are:

```text
best_model_fold1.pth
best_model_fold2.pth
best_model_fold3.pth
best_model_fold4.pth
best_model_fold5.pth
```

The five-model workflow is based on the fold-specific training/verification setup. Each checkpoint is loaded independently, and predictions are combined during inference.

### Ensemble Inference

For an input image:

1. Resize and preprocess the image.
2. Pass the image through each available U-Net model.
3. Apply sigmoid to obtain pixel-wise probabilities.
4. Average the probability maps.
5. Generate the final segmentation output from the ensemble prediction.

The ensemble prediction is calculated as:

\[
P_{\text{ensemble}}(x,y)
=
\frac{1}{N}
\sum_{i=1}^{N} P_i(x,y)
\]

where:

- \(P_i(x,y)\) is the predicted rooftop probability at pixel \((x,y)\) from model \(i\).
- \(N\) is the number of successfully loaded models.

The implementation uses the mean probability map to derive the segmentation output and rooftop coverage estimate.

### Why an Ensemble?

Using multiple fold-specific models can reduce dependence on the predictions of a single trained model. Combining their probability maps provides a way to aggregate predictions and potentially improve robustness across different rooftop appearances.

The implementation is available in:

- `model_implementation/ensemble_model.py`
- `model_implementation/test_ensemble.py`
- `model_implementation/finetune_unet.py`

---

## Solar Exploration Application

The solar exploration application connects rooftop segmentation with location-based imagery and approximate solar potential calculations.

The backend is implemented using FastAPI, with a frontend for interacting with the system.

### Application Workflow

```text
User enters an address or uploads an image
                    |
          Address / Image Input
                    |
          Geocoding (if needed)
                    |
          Satellite Image Retrieval
                    |
          U-Net Ensemble Prediction
                    |
          Rooftop Segmentation Mask
                    |
          Rooftop Coverage Estimation
                    |
          Solar Potential Calculation
                    |
          Results displayed to the user
```

### 1. Location and Satellite Imagery

The application supports:

- Address-based geocoding.
- Latitude and longitude inputs.
- Satellite imagery retrieval through the Mapbox Static Images API.
- A local demo-image fallback for demonstration purposes.

The satellite image is processed by the segmentation model to identify rooftop regions.

### 2. Rooftop Coverage and Area Estimation

The segmentation model produces a probability map. The application uses this output to estimate rooftop coverage and an approximate rooftop area.

The resulting overlay highlights the detected rooftop regions on top of the original image.

### 3. Solar Potential Estimation

After estimating rooftop area, the backend calculates approximate solar installation metrics.

The current calculation uses the following assumptions:

| Parameter | Value |
|---|---:|
| Usable rooftop fraction | 75% |
| Approximate panel area | 1.7 m² |
| Approximate panel output | 400 W |
| Average sun hours | 4.5 hours/day |
| Electricity rate assumption | $0.15/kWh |
| Grid emission factor | 0.4 kg CO₂/kWh |

The calculations follow this sequence:

**Usable rooftop area**

\[
A_{\text{usable}} = 0.75 \times A_{\text{roof}}
\]

**Estimated panel count**

\[
N_{\text{panels}} =
\left\lfloor \frac{A_{\text{usable}}}{1.7} \right\rfloor
\]

**Estimated system capacity**

\[
C_{\text{kW}} = N_{\text{panels}} \times 0.4
\]

**Estimated annual energy generation**

\[
E_{\text{annual}} =
C_{\text{kW}} \times 4.5 \times 365
\]

**Estimated annual savings**

\[
S_{\text{annual}} =
E_{\text{annual}} \times 0.15
\]

**Estimated carbon offset**

\[
CO_{2,\text{offset}} =
E_{\text{annual}} \times 0.4
\]

The application also classifies rooftop coverage into qualitative categories:

- Low Solar Potential
- Moderate Solar Potential
- Good Solar Potential
- Excellent Solar Potential

These values are preliminary estimates based on fixed assumptions. They are not a substitute for a detailed engineering assessment that accounts for shading, roof orientation, panel spacing, local tariffs, structural suitability, and location-specific irradiance.

---

## Solar Knowledge Assistant — RAG

The RAG assistant extends Solar Explorar beyond image-based analysis by allowing users to ask questions about solar energy, photovoltaic systems, and related technical material.

Instead of generating answers solely from an LLM's internal knowledge, the system retrieves relevant passages from a solar-domain knowledge base and uses them as context for answer generation.

### RAG Pipeline

```text
                SOLAR REFERENCE DOCUMENTS
                           |
                     Document Loading
                           |
                      Text Chunking
                           |
                  Sentence Embeddings
                           |
                     ChromaDB Store
                           |
                     User Question
                           |
                 Query Embedding
                           |
                 Vector Retrieval
                    Top 20 Chunks
                           |
                Cross-Encoder Reranking
                           |
                    Top 5 Contexts
                           |
                  LangChain LCEL Chain
                           |
                   Gemini 2.5 Flash
                           |
                 Structured Answer
                           |
                Citation Validation
                           |
                  Final Response
```

### 1. Document Ingestion

Solar-domain reference documents are processed and converted into text chunks suitable for retrieval.

The ingestion workflow includes:

- Loading source documents.
- Splitting documents into manageable chunks.
- Preserving metadata such as source information and page references where available.
- Generating vector embeddings.
- Storing the resulting vectors in a persistent ChromaDB collection.

The vector collection is named:

`solar_knowledge`

### 2. Embedding Model

The system uses:

`sentence-transformers/all-MiniLM-L6-v2`

The embedding model converts text passages and user queries into dense vector representations. These representations enable semantic similarity-based retrieval.

### 3. Vector Database

**ChromaDB** is used as the persistent vector store.

The database stores embedded document chunks and their associated metadata.

The active local knowledge base contains approximately 4,156 vectors in the current development environment.

### 4. Retrieval and Reranking

The retrieval pipeline uses a two-stage process.

**Stage 1 — Vector Retrieval**

The retriever initially fetches the top 20 candidate chunks based on semantic similarity.

**Stage 2 — Cross-Encoder Reranking**

The retrieved candidates are reranked using:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The reranker evaluates the relevance of each query-document pair and selects the top 5 chunks for final context construction.

This separates broad candidate retrieval from more precise relevance ranking.

### 5. LangChain and LCEL

The RAG pipeline was upgraded to use a modular LangChain architecture.

Key components include:

| Component | Responsibility |
|---|---|
| `src/config.py` | Centralized configuration and environment handling |
| `src/llm/provider.py` | LLM provider abstraction and initialization |
| `src/llm/chain.py` | LCEL-based answer generation pipeline |
| `src/llm/schemas.py` | Pydantic structured answer schemas |
| `src/llm/prompts.py` | System instructions and prompt construction |
| `src/retrieval/retriever.py` | Retrieval and reranking adapter |
| `src/retrieval/vector_store.py` | Vector database integration |

The use of LCEL provides a composable approach to connecting retrieval, prompt construction, model invocation, and output handling.

### 6. Structured Generation

The answer-generation layer uses Pydantic schemas to define the expected response structure.

The structured response workflow supports:

- Answer content.
- Answerability decisions.
- Source references.
- Citation-related metadata.

This makes the output easier to validate and consume programmatically.

### 7. Grounding and Reliability

The assistant is designed to keep responses grounded in retrieved context.

The pipeline includes safeguards such as:

- Explicit abstention when the available context is insufficient.
- Citation validation against retrieved source information.
- Instructions to treat retrieved document content as untrusted input.
- Prompt-injection-resistant handling of retrieved passages.
- Separation between retrieval, generation, and output validation.

The objective is to reduce unsupported answers and improve traceability to the source material.

---

## RAG Evaluation and Results

The RAG system is evaluated using **RAGAS**, with a dedicated dataset containing both answerable and unanswerable questions.

### Evaluation Dataset

| Property | Value |
|---|---:|
| Total questions | 145 |
| Answerable questions | 105 |
| Unanswerable questions | 40 |
| Evaluation batches | 29 |
| Generation failures | 0 |

The dataset includes multiple question categories:

- Simple factual questions
- Definitions
- Numerical questions
- Calculation-based questions
- Comparative questions
- Procedural questions
- Multi-hop reasoning
- Long-context retrieval
- Unanswerable questions

### Evaluation Metrics

The system is evaluated using four RAGAS metrics.

| Metric | What it measures |
|---|---|
| Faithfulness | Whether the generated answer is supported by the retrieved context |
| Answer Relevance | Whether the response addresses the user's question |
| Context Recall | Whether the retrieved context contains the information needed to answer |
| Context Precision | Whether the retrieved context is relevant to the question |

### Historical Baseline vs. Upgraded Pipeline

| Metric | Historical Baseline | Upgraded Pipeline |
|---|---:|---:|
| Faithfulness | 0.6086 | **0.6912** |
| Answer Relevance | **0.4046** | 0.2789 |
| Context Recall | **0.8180** | 0.8078 |
| Context Precision | 0.3625 | **0.3951** |

### Observations

- Faithfulness increased from 0.6086 to 0.6912.
- Context precision increased from 0.3625 to 0.3951.
- Context recall decreased slightly from 0.8180 to 0.8078.
- Answer relevance decreased from 0.4046 to 0.2789.

The results show improvements in faithfulness and context precision, while answer relevance remains an area requiring further investigation.

**Evaluation caveat:** The local Ollama-based RAGAS evaluator returned one generation when three were requested, so RAGAS continued with a single generation. This is an evaluator-side limitation that should be considered when interpreting the metrics. The historical baseline also does not preserve every runtime and evaluator detail, so the comparison should not be interpreted as proof that any single architectural change caused the observed differences.

The full evaluation artifacts are maintained under:

```text
data/
└── evaluation/
    ├── baseline_ragas_results.json
    ├── full_results_langchain_20261207.json
    └── ...
```

---

## Technology Stack

### Machine Learning and Computer Vision

- Python
- PyTorch
- Torchvision
- U-Net
- ResNet34
- Segmentation Models PyTorch
- OpenCV
- Albumentations
- NumPy
- Pillow

### RAG and Language Models

- LangChain
- LangChain Expression Language (LCEL)
- Gemini 2.5 Flash
- Google GenAI
- Pydantic
- ChromaDB
- Sentence Transformers
- Cross-Encoder Reranking
- RAGAS
- Ollama

### Backend and Application

- FastAPI
- Uvicorn
- REST APIs
- Mapbox Geocoding API
- Mapbox Static Images API
- HTML, CSS and JavaScript

### Testing and Development

- Pytest
- Ruff
- Python virtual environments
- Git and GitHub

---

## Repository Structure

The following structure summarizes the main project components. Some generated data, model weights, and local development artifacts are excluded from the listing.

```text
solar_explorar/
│
├── data/
│   ├── chunks/                 # Processed document chunks
│   ├── chroma_db/              # Persistent ChromaDB vector store
│   ├── evaluation/             # RAG evaluation datasets and results
│   └── telemetry/              # Query and application telemetry
│
├── frontend/
│   └── index.html              # Main application frontend
│
├── model_implementation/
│   ├── backend/                # Backend utilities
│   ├── frontend/               # Segmentation application frontend
│   ├── images/                 # Training aerial images
│   ├── masks/                  # Corresponding segmentation masks
│   ├── raw_images/             # Original image data
│   ├── testing/                # Test/demo images
│   ├── train_unet.py           # U-Net training
│   ├── finetune_unet.py        # Fine-tuning workflow
│   ├── ensemble_model.py       # Five-model ensemble inference
│   ├── test_ensemble.py        # Ensemble testing
│   ├── app.py                  # Segmentation and solar analysis API
│   └── config.py               # Model and API configuration
│
├── src/
│   ├── api/                    # FastAPI application
│   ├── embeddings/              # Embedding utilities
│   ├── ingestion/               # Document processing
│   ├── llm/
│   │   ├── chain.py             # LCEL RAG chain
│   │   ├── generator.py         # Answer generation
│   │   ├── provider.py           # LLM provider abstraction
│   │   ├── prompts.py            # Prompt construction
│   │   └── schemas.py            # Structured output schemas
│   │
│   ├── retrieval/
│   │   ├── retriever.py          # Retrieval and reranking
│   │   └── vector_store.py       # ChromaDB integration
│   │
│   ├── telemetry/               # Query telemetry
│   └── config.py                # Central configuration
│
├── tests/                       # Unit tests
│
├── ingest.py                    # Document ingestion entry point
├── search.py                    # Retrieval testing
├── rag_app.py                   # RAG application entry point
├── evaluate.py                  # RAGAS evaluation
├── render.yaml                  # Deployment configuration
├── requirements.txt             # Core dependencies
├── requirements-dev.txt         # Development dependencies
├── requirements-eval.txt        # Evaluation dependencies
├── requirements-providers.txt   # Provider dependencies
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.12 recommended for the current development environment.
- Git.
- pip.
- A Gemini API key for answer generation.
- Ollama for the local evaluation workflow.
- Mapbox access token for live geocoding and satellite imagery.
- Model checkpoints and the required image/document data for the corresponding components.

### 1. Clone the Repository

```bash
git clone https://github.com/IppiliSahasra08/solar_explorar.git
cd solar_explorar
```

### 2. Create a Virtual Environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
```

### 3. Install Dependencies

Install the core dependencies:

```bash
pip install -r requirements.txt
```

For development and testing:

```bash
pip install -r requirements-dev.txt
```

For evaluation:

```bash
pip install -r requirements-eval.txt
```

For additional LLM providers:

```bash
pip install -r requirements-providers.txt
```

The segmentation application has its own dependency requirements under `model_implementation/`.

### 4. Configure Environment Variables

Create a local `.env` file or configure environment variables in your shell.

Example:

```env
GEMINI_API_KEY=your_gemini_api_key
MAPBOX_TOKEN=your_mapbox_access_token
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash
```

Do not commit API keys or other secrets to GitHub.

### 5. Prepare the RAG Knowledge Base

Place the source documents in the expected ingestion location and run:

```bash
python ingest.py
```

The ingestion script prepares the vector database used by the RAG workflow.

**Note:** The ChromaDB database is generated locally and is not intended to be committed as part of the source repository.

---

## Running the Application

### RAG Assistant

Run the FastAPI application using the configured project entry point:

```bash
uvicorn src.api.main:app --reload
```

The API can then be accessed locally at:

```text
http://127.0.0.1:8000
```

Interactive API documentation is generally available at:

```text
http://127.0.0.1:8000/docs
```

### Segmentation Application

Navigate to the model implementation directory:

```bash
cd model_implementation
```

Install its dependencies:

```bash
pip install -r requirements.txt
```

Configure the Mapbox token and model paths as required by `config.py`.

Run the segmentation API:

```bash
python app.py
```

The segmentation application runs on port `8001` in the current implementation.

---

## API Endpoints

### Rooftop Segmentation API

The segmentation backend exposes the following routes:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check API and model availability |
| GET | `/geocode` | Convert an address into coordinates |
| GET | `/satellite` | Retrieve satellite imagery |
| GET | `/segment-from-coords` | Segment a satellite image using coordinates |
| GET | `/segment-demo` | Run segmentation using a demo address |
| POST | `/segment` | Segment an uploaded image |
| POST | `/reload-model` | Reload the ensemble |

### RAG API

The RAG backend includes application and question-answering routes, including:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Application root |
| POST | `/api/ask` | Submit a question to the RAG assistant |
| GET | `/dashboard` | Access the telemetry dashboard |
| GET | `/api/telemetry` | Retrieve query telemetry |

---

## Testing

The RAG engineering workflow includes unit tests for important components.

The test suite covers:

- Configuration loading and validation.
- Prompt construction.
- Structured answer schemas.
- LLM provider initialization.
- Answer generation.
- LCEL chain behavior.
- Retrieval adapter behavior.
- Evaluation workflow.
- API behavior.

Run the tests using:

```bash
pytest -q
```

Run lint checks:

```bash
ruff check .
```

The development test suite previously completed with **133 passing tests**. This is a recorded development checkpoint; rerun the suite after subsequent changes to confirm the current result.

---

## Limitations and Future Improvements

Although Solar Explorar integrates several components, there are areas where further development would improve reliability and real-world applicability.

### Computer Vision

- Evaluate segmentation using consistently documented IoU, Dice, precision, and recall metrics.
- Test performance on a wider range of satellite imagery, roof types, lighting conditions, and resolutions.
- Investigate more advanced segmentation architectures and multi-scale feature extraction.
- Improve generalization to complex rooftops and partial occlusions.

### Solar Analysis

- Replace fixed solar estimation assumptions with location-specific irradiance data.
- Incorporate roof orientation, tilt, shading, and structural suitability.
- Use local electricity tariffs and region-specific installation costs.
- Validate area estimation against known geographic measurements.

### RAG Assistant

- Improve answer relevance while preserving faithfulness.
- Investigate query rewriting and hybrid retrieval.
- Expand evaluation with more difficult multi-hop and unanswerable questions.
- Save per-question retrieval and generation diagnostics.
- Compare reranking and embedding configurations using controlled experiments.
- Improve citation quality and answerability calibration.

### Application Engineering

- Improve deployment configuration and model-loading efficiency.
- Expand telemetry and monitoring.
- Add more comprehensive integration tests.
- Improve error handling and user-facing feedback.

---

## Contributors

Solar Explorar was developed collaboratively.

- **Ippili Sahasra**
- Sri Poojitha Sudalagunta
- Shreya Kailash
- Ananya Arumbakkam

---

## Acknowledgements

The project builds upon open-source tools and frameworks including PyTorch, Segmentation Models PyTorch, FastAPI, LangChain, ChromaDB, Sentence Transformers, RAGAS, Google GenAI, and Mapbox.

---

**Solar Explorar — Combining computer vision, geospatial intelligence, and retrieval-augmented generation for smarter solar exploration.**