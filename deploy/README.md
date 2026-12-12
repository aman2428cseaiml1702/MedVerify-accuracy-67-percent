# Deploy MedVerify

Hugging Face Spaces runs Gradio, FAISS, and the model checkpoints. Vercel forwards requests to the running app and provides the public URL.

## 1. Start the backend

1. Create a Hugging Face Space with the **Gradio** SDK and a public app endpoint.
2. From a clone of this GitHub repository, install the Hugging Face CLI and upload the runtime files. Replace the example owner and slug with yours.

   ```bash
   python -m pip install --upgrade huggingface_hub
   hf auth login
   hf upload YOUR_OWNER/YOUR_SPACE . . --repo-type space --include "README.md" "requirements.txt" "src/*.py" "src/*.css" "src/*.png" "data/evidence_dataset.csv" "data/evidence_embeddings.npy"
   ```

3. Wait for the Space to build. Open the direct app origin shown in the Space, such as `https://your-owner-your-space.hf.space`, and verify a claim. A Space can take time to wake up after being idle.

Curated and Live modes can run without credentials. The text model is preloaded by the Space build. Keep paid API credentials off a publicly accessible demo unless you plan to control access to that deployment.

## 2. Add the Vercel URL

1. Import the GitHub repository in Vercel.
2. Set **Root Directory** to `deploy/vercel` and **Framework Preset** to **Other**.
3. Add `MEDVERIFY_BACKEND_URL` as an environment variable. Use the direct public `https://…hf.space` origin, without the `/spaces/…` path.
4. Deploy. Open the Vercel URL and submit a test claim to verify that the Gradio queue returns a result through the rewrite.

If the Vercel URL gives an error, test the same claim on the direct Space URL first. That distinguishes a backend startup problem from a rewrite problem.

## Alternative hosting on Render

Create a Python **Web Service** linked to the GitHub repository.

| Field | Value |
|---|---|
| Branch | `main` |
| Root Directory | Leave blank |
| Build Command | `bash deploy/render/build.sh` |
| Start Command | `python -m src.app` |

Choose an instance with enough RAM for PyTorch and both models. The 512 MB service is too small for this model stack. Test a real claim after the service comes up because model loading happens on demand.

To enable Gemini, add `GEMINI_API_KEY` in the Render service's **Environment** settings. Anyone who can submit a claim to a public service can make requests against its configured Gemini quota.
