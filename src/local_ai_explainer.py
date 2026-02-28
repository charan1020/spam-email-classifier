from transformers import pipeline
import torch

# initialize text generator with the appropriate task name and device
# (older versions of transformers used "text2text-generation", but
# the installed 5.x release only recognizes "text-generation").
# we wrap creation in a function so import-time failures don't crash the
# application and we can gracefully fall back if something goes wrong.

def _create_generator():
    task = "text-generation"
    device = 0 if torch.cuda.is_available() else -1
    try:
        return pipeline(task, model="google/flan-t5-small", device=device)
    except Exception as e:
        # pipeline may fail if the model can't be downloaded or the task is
        # incorrect; log the exception and continue with a None generator.
        print(f"[local_ai_explainer] failed to initialize generator: {e}")
        return None

# create a global generator instance (may be None on failure)
generator = _create_generator()

def explain_message(message: str, prediction: int) -> str:
    """Return a natural-language explanation for a model prediction.

    Parameters
    ----------
    message : str
        The original email or text that was classified.
    prediction : int
        Numeric class returned by the spam model (1 == spam).

    If the underlying text generator failed to initialize, we return a
    simple fallback message instead of raising an exception.
    """

    label = "Spam" if prediction == 1 else "Not Spam"

    prompt = f"""
    The following message was classified as {label}.

    Message:
    {message}

    Explain why it might be classified this way.
    If it is spam, suggest a safer alternative.
    """

    if generator is None:
        return "Explanation unavailable (generator not initialized)."

    # the pipeline returns a list of dicts; use .get to avoid KeyError
    result = generator(prompt, max_length=150, do_sample=False)
    if not result or not isinstance(result, list):
        return "No explanation generated."

    return result[0].get("generated_text", "")
