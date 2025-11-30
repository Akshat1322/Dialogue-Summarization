import streamlit as st
import torch
from transformers import T5TokenizerFast, T5ForConditionalGeneration


@st.cache_resource
def load_model():
    model = T5ForConditionalGeneration.from_pretrained("./t5-samsum-model")
    tokenizer = T5TokenizerFast.from_pretrained("./t5-samsum-model")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    return model, tokenizer, device

model, tokenizer, device = load_model()

st.title(" Dialogue Summarization App (T5 - SAMSum)")
st.write("Enter any conversation/dialogue below and the model will generate a summary.")


def summarize_text(dialogue):
    inputs = tokenizer(
        dialogue,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=128,
        num_beams=4,
        no_repeat_ngram_size=3,
        length_penalty=1.0
    )

    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary


dialogue_input = st.text_area("Enter a dialogue:")

if st.button("Summarize"):
    if dialogue_input.strip() == "":
        st.warning("Please enter some dialogue text.")
    else:
        with st.spinner("Generating summary..."):
            result = summarize_text(dialogue_input)
        st.subheader("Summary")
        st.success(result)

st.sidebar.title("About")
st.sidebar.write("""
This summarization app uses a fine-tuned **T5-small model** on the **SAMSum Dialogue Dataset**.

- Encoder-Decoder Transformer  
- Beam Search (num_beams=4)  
- Max input length = 512  
- Max summary length = 128  
""")
