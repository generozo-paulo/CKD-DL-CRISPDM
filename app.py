import os
import numpy as np
import tensorflow as tf
import gradio as gr
import matplotlib
from PIL import Image

MODEL_PATH = 'best_stone_model.keras'
model = None
resnet_grad_model = None

def load_stone_model():
    global model, resnet_grad_model
    if not os.path.exists(MODEL_PATH):
        return False
    
    # Carrega o modelo salvo
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # Prepara o modelo auxiliar para extrair as ativações do Grad-CAM
    resnet = model.get_layer('resnet50v2')
    last_conv_layer_name = 'post_relu'
    resnet_grad_model = tf.keras.models.Model(
        [resnet.inputs], [resnet.get_layer(last_conv_layer_name).output, resnet.output]
    )
    return True

def predict_and_explain(input_image):
    if input_image is None:
        return "Por favor, envie uma imagem válida.", None
        
    if model is None:
        if not load_stone_model():
            return f"Erro: Modelo '{MODEL_PATH}' não encontrado. Baixe do Colab e coloque nesta pasta.", None
            
    # Redimensiona a imagem para o tamanho exigido pela rede (224x224)
    img = input_image.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)
    
    # Aplica o pré-processamento do ResNet50V2
    x = tf.keras.applications.resnet_v2.preprocess_input(np.copy(img_batch))
    
    # ------------------ PREDIÇÃO E GRAD-CAM ------------------
    with tf.GradientTape() as tape:
        last_conv_output, resnet_out = resnet_grad_model(x)
        
        # Passa pelo "topo" da rede
        pooled = model.get_layer('global_average_pooling2d')(resnet_out)
        dense_out = model.get_layer('dense')(pooled)
        preds = model.get_layer('dense_1')(dense_out)
        class_channel = preds[:, 0]
    
    pred_prob = preds.numpy()[0][0]
    
    # Regra de Classificação
    if pred_prob > 0.5:
        resultado_txt = f"🚨 DETECTADO: Cálculo Renal (Probabilidade: {pred_prob*100:.1f}%)"
    else:
        resultado_txt = f"✅ NORMAL (Probabilidade de cálculo: {pred_prob*100:.1f}%)"
        
    # Extração dos Gradientes (Grad-CAM)
    grads = tape.gradient(class_channel, last_conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    last_conv_layer_output = last_conv_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()
    
    # ------------------ SOBREPOSIÇÃO DA IMAGEM ------------------
    heatmap_uint8 = np.uint8(255 * heatmap)
    jet = matplotlib.colormaps.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_uint8]
    
    jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img_array.shape[1], img_array.shape[0]))
    jet_heatmap = tf.keras.preprocessing.image.img_to_array(jet_heatmap)
    
    # 40% opacidade do heatmap sobre a imagem original
    superimposed_img = jet_heatmap * 0.4 + img_array
    superimposed_img = tf.keras.preprocessing.image.array_to_img(superimposed_img)
    
    return resultado_txt, superimposed_img

# ------------------ INTERFACE COM GRADIO ------------------
with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown("<h1 style='text-align: center;'>🏥 Assistente Clínico IA: Diagnóstico de Cálculo Renal</h1>")
    gr.Markdown("Ferramenta de Suporte à Decisão Clínica. Faça o upload de uma radiografia ou tomografia para avaliação e explicabilidade visual.")
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Imagem do Paciente (Upload)")
            analyze_btn = gr.Button("Analisar Imagem", variant="primary")
            
        with gr.Column():
            resultado_output = gr.Textbox(label="Diagnóstico da Inteligência Artificial", lines=2)
            image_output = gr.Image(type="pil", label="Mapa de Calor Clínico (Grad-CAM)")
            
    analyze_btn.click(fn=predict_and_explain, inputs=image_input, outputs=[resultado_output, image_output])
    
    gr.Markdown("**Aviso legal:** Este sistema não substitui o julgamento profissional de um médico radiologista.")

if __name__ == "__main__":
    print("Iniciando a interface Gradio...")
    load_stone_model()
    # share=True permite que o Colab gere um link público temporário
    app.launch(share=True)
