import dash
from dash import dcc, html, Input, Output, State, ctx
from PIL import Image, ImageDraw, ImageFilter
import torch
from transformers import (
    AutoProcessor, BlipForQuestionAnswering,
    DetrImageProcessor, DetrForObjectDetection,
    BlipForConditionalGeneration
)
from peft import PeftModel
import os
import io
import base64
from functools import lru_cache
import warnings

warnings.filterwarnings("ignore")

LORA_MODEL_PATH = "neon_intelligence_model/final_model"
BASE_MODEL_NAME = "Salesforce/blip-vqa-base"

DETR_MODEL_NAME = "facebook/detr-resnet-50"
DETR_THRESHOLD = 0.8
RATIONALE_MODEL_NAME = "Salesforce/blip-image-captioning-base"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def pil_to_base64(pil_image, is_thumbnail=False):
    buffer = io.BytesIO()
    if is_thumbnail:
        pil_image.thumbnail((100, 100))
    pil_image.save(buffer, format="PNG")
    base64_string = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{base64_string}"


def base64_to_pil(base64_string):
    base64_string = base64_string.split(',')[1]
    image_data = base64.b64decode(base64_string)
    return Image.open(io.BytesIO(image_data)).convert("RGB")


@lru_cache(maxsize=1)
def load_models():
    print(f"Application is starting on {DEVICE}... loading models.")

    if not os.path.exists(LORA_MODEL_PATH):
        print(f"Error: Model directory '{LORA_MODEL_PATH}' not found.")
        print("Please ensure your training finished successfully.")
        return None, None, None, None, None, None

    try:
        print("Loading Base VQA Model...")
        vqa_processor = AutoProcessor.from_pretrained(BASE_MODEL_NAME)
        base_vqa_model = BlipForQuestionAnswering.from_pretrained(BASE_MODEL_NAME)

        print("Loading Trained LoRA Adapters...")
        vqa_model = PeftModel.from_pretrained(base_vqa_model, LORA_MODEL_PATH)
        vqa_model.to(DEVICE)
        vqa_model.eval()
        print("Neon Intelligence VQA Loaded Successfully.")

        detr_processor = DetrImageProcessor.from_pretrained(DETR_MODEL_NAME)
        detr_model = DetrForObjectDetection.from_pretrained(DETR_MODEL_NAME, ignore_mismatched_sizes=True)
        detr_model.to(DEVICE)
        print("DETR Loaded.")

        rationale_processor = AutoProcessor.from_pretrained(RATIONALE_MODEL_NAME)
        rationale_model = BlipForConditionalGeneration.from_pretrained(RATIONALE_MODEL_NAME)
        rationale_model.to(DEVICE)
        print("Rationale Model Loaded.")

        return vqa_processor, vqa_model, detr_processor, detr_model, rationale_processor, rationale_model

    except Exception as e:
        print(f"CRITICAL ERROR loading models: {e}")
        return None, None, None, None, None, None


def generate_saliency_map(image, processor, model):
    inputs = processor(images=image, return_tensors="pt").to(DEVICE)
    outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=DETR_THRESHOLD)[0]

    bg = image.copy().filter(ImageFilter.GaussianBlur(10))

    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)

    for box in results["boxes"]:
        box_list = [round(i, 2) for i in box.tolist()]
        draw.ellipse(box_list, fill=255)

    soft_mask = mask.filter(ImageFilter.GaussianBlur(15))
    saliency_image = Image.composite(image, bg, soft_mask)
    return saliency_image


def get_vqa_answer(image, question, processor, model):
    inputs = processor(images=image, text=question, return_tensors="pt").to(DEVICE)
    generated_ids = model.generate(**inputs, max_new_tokens=20)
    answer = processor.decode(generated_ids[0], skip_special_tokens=True)
    return answer.strip()


def get_textual_rationale(image, question, answer, processor, model):
    try:
        prompt = f"Question: {question} Answer: {answer}. The image shows"

        inputs = processor(images=image, text=prompt, return_tensors="pt").to(DEVICE)

        outputs = model.generate(
            **inputs,
            max_new_tokens=40,
            num_beams=5,
            min_length=5,
            repetition_penalty=1.5,
            no_repeat_ngram_size=2
        )

        input_len = inputs.input_ids.shape[1]
        new_tokens = outputs[0][input_len:] if outputs.shape[1] > input_len else outputs[0]
        rationale = processor.decode(new_tokens, skip_special_tokens=True).strip()

        bad_phrases = ["provide a visual justification", "describe the key visual features", "why the answer",
                       "furry texture"]
        is_bad_output = any(phrase in rationale.lower() for phrase in bad_phrases)

        if not rationale or len(rationale) < 5 or is_bad_output:
            print("   -> Fallback: Generating standard caption for rationale.")

            inputs_fallback = processor(images=image, return_tensors="pt").to(DEVICE)
            outputs_fb = model.generate(**inputs_fallback, max_new_tokens=30)
            caption = processor.decode(outputs_fb[0], skip_special_tokens=True)

            return f"I can see {caption}, which supports the answer '{answer}'."

        if not rationale.startswith("because") and not rationale.startswith("I see"):
            return f"Because the image shows {rationale}"

        return rationale

    except Exception as e:
        print(f"Rationale Error: {e}")
        return "Could not generate detailed rationale."


def get_visual_explanation(image, processor, model, id2label):
    inputs = processor(images=image, return_tensors="pt").to(DEVICE)
    outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=DETR_THRESHOLD)[0]

    annotated_image = image.copy()
    draw = ImageDraw.Draw(annotated_image)
    detected_labels = []

    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        label_name = id2label.get(label.item(), "unknown")
        detected_labels.append(label_name)

        box = [round(i, 2) for i in box.tolist()]
        draw.rectangle(box, outline="#6a11cb", width=3)

        text_bbox = draw.textbbox((box[0], box[1]), label_name)
        if text_bbox[2] > text_bbox[0] and text_bbox[3] > text_bbox[1]:
            draw.rectangle(text_bbox, fill="#6a11cb")
            draw.text((box[0], box[1]), f"{label_name}", fill="white")

    return annotated_image, list(set(detected_labels))


vqa_processor, vqa_model, detr_processor, detr_model, rationale_processor, rationale_model = load_models()

if vqa_processor is None:
    print("FATAL ERROR: Could not load models. App stopping.")
    exit()

print("Models loaded successfully. Dash app is ready.")

app = dash.Dash(
    __name__,
    suppress_callback_exceptions=True,
    external_stylesheets=['/assets/styles.css']
)
app.title = "Neon Intelligence VQA"
server = app.server


def create_app_layout():
    return html.Div(id="root", children=[
        html.Div(className="particle-background"),
        dcc.Store(id='history-store', storage_type='session', data=[]),
        dcc.Store(id='settings-store', storage_type='session', data={'glow': 'On', 'speed': 'Fast'}),

        html.Div(className="sidebar", children=[
            html.H1("🧠 VQA", id="main-title"),
            html.H2("Neon Intelligence", id="subtitle"),
            dcc.Tabs(
                id="main-tabs",
                value='tab-dashboard',
                vertical=True,
                className="sidebar-tabs",
                children=[
                    dcc.Tab(label='🧠 Dashboard', value='tab-dashboard', className='custom-tab',
                            selected_className='custom-tab--selected'),
                    dcc.Tab(label='🔍 VQA Explorer', value='tab-vqa', className='custom-tab',
                            selected_className='custom-tab--selected'),
                    dcc.Tab(label='📜 History Log', value='tab-history', className='custom-tab',
                            selected_className='custom-tab--selected'),
                    dcc.Tab(label='💡 Insights', value='tab-insights', className='custom-tab',
                            selected_className='custom-tab--selected'),
                    dcc.Tab(label='⚙️ Settings', value='tab-settings', className='custom-tab',
                            selected_className='custom-tab--selected'),
                ]
            ),
        ]),

        html.Div(id="main-content")
    ])


app.layout = create_app_layout()


@app.callback(
    Output('main-content', 'children'),
    Input('main-tabs', 'value'),
    State('settings-store', 'data')
)
def update_tab_content(tab_value, settings_data):
    if tab_value == 'tab-dashboard':
        return html.Div(className="dashboard-container", children=[
            html.Div(className="mascot-container", children=[
                html.Div(className="ai-mascot", children=[
                    html.Div(className="mascot-core")
                ])
            ]),
            html.H3("NEON 👁️", className="mascot-name"),
            html.H2("Welcome to Neon Intelligence"),
            html.P("Your locally trained, explainable Visual Question Answering Assistant."),
            html.Hr(className="dashboard-divider"),

            html.H2("Visual Cortex Status", style={'marginTop': '2rem'}),
            html.Div(className="neural-core-container", children=[
                html.Div(className="nc-layer nc-input-layer", children=[html.Div(className="nc-node")] * 3),
                html.Div(className="nc-connections nc-connections-1", children=[html.Div(className="nc-particle")] * 6),
                html.Div(className="nc-layer nc-hidden-layer", children=[html.Div(className="nc-node")] * 4),
                html.Div(className="nc-connections nc-connections-2", children=[html.Div(className="nc-particle")] * 6),
                html.Div(className="nc-layer nc-output-layer", children=[html.Div(className="nc-node")] * 2),
            ]),
        ])

    elif tab_value == 'tab-vqa':
        return html.Div(className="vqa-container", children=[
            dcc.Upload(
                id='upload-image',
                children=html.Div(['Drag and Drop or ', html.A('Select an Image')]),
                className='upload-placeholder',
                multiple=False
            ),
            html.Div(id='main-container', className='main-container-hidden', children=[
                html.Img(id='uploaded-image-display', src=None),
                dcc.Input(id='question-input', type='text',
                          placeholder='Ask a question (e.g., "What is the man holding?")'),
                html.Button('Generate Answer', id='submit-button', n_clicks=0),
                dcc.Loading(id="loading-spinner", type="default", children=html.Div(id="loading-output")),
                html.Div(id='results-area')
            ])
        ])

    elif tab_value == 'tab-history':
        return html.Div(className="history-container", children=[
            html.H2("Session History"),
            html.Div(id='history-output')
        ])

    elif tab_value == 'tab-insights':
        return html.Div(className="insights-container", children=[
            html.H2("Model Architecture"),
            html.P("Base: BLIP-Base | Adapter: LoRA (Rank 16) | Vision: ViT"),
            html.Hr(className="dashboard-divider"),
            html.Div(className="stats-panel-container", children=[
                html.Div(className="stat-card", children=[html.P("Model Size"), html.H4("~600MB VRAM")]),
                html.Div(className="stat-card", children=[html.P("Inference Time"), html.H4("~0.2s")]),
                html.Div(className="stat-card", children=[html.P("Training Epochs"), html.H4("5")]),
            ])
        ])

    elif tab_value == 'tab-settings':
        current_glow = settings_data.get('glow', 'On') if settings_data else 'On'
        glow_cls = "toggle-switch" if current_glow == 'On' else "toggle-switch-off"
        return html.Div(className="settings-container", children=[
            html.H2("Settings"),
            html.Div(className="setting-item", children=[
                html.P("Neon Glow Effects"),
                html.Button(current_glow, id="toggle-glow-btn", className=glow_cls)
            ])
        ])

    return html.Div("404 Tab Not Found")


@app.callback(
    [Output('results-area', 'children'),
     Output('main-container', 'className'),
     Output('uploaded-image-display', 'src'),
     Output('upload-image', 'className'),
     Output('history-store', 'data')],
    [Input('submit-button', 'n_clicks'),
     Input('upload-image', 'contents')],
    [State('question-input', 'value'),
     State('upload-image', 'contents'),
     State('history-store', 'data')]
)
def update_vqa_output(n_clicks, upload_contents, question, state_contents, history_data):
    triggered_id = ctx.triggered_id

    if triggered_id == 'upload-image' and upload_contents is not None:
        return [], 'main-container', upload_contents, 'upload-placeholder-hidden', dash.no_update

    if triggered_id == 'submit-button' and n_clicks > 0 and state_contents is not None:
        if not question:
            return [html.Div("Please enter a question.",
                             className="result-card error")], 'main-container', state_contents, 'upload-placeholder-hidden', dash.no_update

        raw_image = base64_to_pil(state_contents)

        answer = get_vqa_answer(raw_image, question, vqa_processor, vqa_model)
        answer_card = html.Div([
            html.H2("💡 Answer"),
            html.P(f"Q: {question}"),
            html.H3(answer, style={'color': '#00FFEA', 'marginTop': '0.5rem'})
        ], className="result-card success")

        annotated_img, labels = get_visual_explanation(raw_image, detr_processor, detr_model,
                                                       detr_model.config.id2label)
        visual_b64 = pil_to_base64(annotated_img)
        visual_card = html.Div([
            html.H2("👁️ What I See"),
            html.Img(src=visual_b64, style={'width': '100%', 'borderRadius': '10px'}),
            html.P(f"Detected: {', '.join(labels) if labels else 'No specific objects'}")
        ], className="result-card")

        rationale = get_textual_rationale(raw_image, question, answer, rationale_processor, rationale_model)
        rationale_card = html.Div([
            html.H2("🧠 Reasoning"),
            html.P(rationale)
        ], className="result-card info")

        if history_data is None: history_data = []
        history_data.insert(0, {'question': question, 'answer': answer, 'thumb': pil_to_base64(raw_image, True)})

        return [answer_card, visual_card,
                rationale_card], 'main-container', state_contents, 'upload-placeholder-hidden', history_data

    return [], 'main-container-hidden', None, 'upload-placeholder', dash.no_update


@app.callback(
    Output('history-output', 'children'),
    [Input('main-tabs', 'value'), Input('history-store', 'data')]
)
def render_history(tab, data):
    if tab != 'tab-history' or not data: return html.P("No history yet.")
    return [html.Div(className="history-card", children=[
        html.Img(src=item['thumb'], className="history-thumb"),
        html.Div([html.P(f"Q: {item['question']}", className="history-question"),
                  html.P(f"A: {item['answer']}", className="history-answer")])
    ]) for item in data]


@app.callback(
    [Output('toggle-glow-btn', 'children'), Output('toggle-glow-btn', 'className'), Output('settings-store', 'data'),
     Output('root', 'className')],
    Input('toggle-glow-btn', 'n_clicks'),
    State('settings-store', 'data')
)
def update_settings(n_clicks, data):
    if data is None: data = {'glow': 'On'}
    if n_clicks:
        data['glow'] = 'Off' if data['glow'] == 'On' else 'On'

    cls = "toggle-switch" if data['glow'] == 'On' else "toggle-switch-off"
    root_cls = "" if data['glow'] == 'On' else "glow-off"

    return data['glow'], cls, data, root_cls


if __name__ == '__main__':
    app.run(debug=True)