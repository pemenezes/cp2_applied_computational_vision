# Projeto desenvolvido por:
# Pedro Henrique Menezes Mariano Silva / RM97432

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ============================
# Funções existentes (mantidas)
# ============================

def threshold_binary(image, thresh=127, max_val=255,
                     method=cv2.THRESH_BINARY):
    """
    Aplica limiarização simples (threshold fixo).
    - thresh: valor de limiar
    - method: cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV, etc.
    Útil quando já se sabe a faixa de intensidade da região de interesse.
    """
    _, binary = cv2.threshold(image, thresh, max_val, method)
    return binary

def load_image(path: str):
    image = cv2.imread(path)
    if image is None:
        raise ValueError("Imagem não encontrada")
    return image


def convert_2_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def show_image(image, title="Imagem"):
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()


def plot_histogram(image, title="Histograma"):
    plt.hist(image.ravel(), bins=256, range=[0, 256])
    plt.title("Histograma de intensidade")
    plt.xlabel("Intensidade de pixel")
    plt.ylabel("Quantidade de pixels")
    plt.show()


def adjust_brightness_contrast(image, alpha=1.0, beta=0):
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def equalize_image(image):
    return cv2.equalizeHist(image)


def calculate_metrics(image):
    brightness = image.mean()
    contrast = image.std()
    return brightness, contrast


def show_multiple_images(images, titles):
    """
    Exibe múltiplas imagens lado a lado em uma única figura.
    """
    n = len(images)
    plt.figure(figsize=(5 * n, 5))
    for i, (img, title) in enumerate(zip(images, titles)):
        plt.subplot(1, n, i + 1)
        if len(img.shape) == 3:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            plt.imshow(img, cmap='gray')
        plt.title(title)
        plt.axis('off')
    plt.tight_layout()
    plt.show()


# ============================
# Novas funções para imagens 2, 3, 4 e 5
# ============================

def apply_blur(image, kernel_size=(5, 5)):
    """
    Aplica GaussianBlur para suavizar ruído antes de segmentar.
    """
    return cv2.GaussianBlur(image, kernel_size, 0)


def threshold_binary(image, thresh=127, max_val=255,
                     method=cv2.THRESH_BINARY):
    """
    Aplica limiarização simples (threshold fixo).
    - thresh: valor de limiar
    - method: cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV, etc.
    Útil quando já se sabe a faixa de intensidade da região de interesse.
    """
    _, binary = cv2.threshold(image, thresh, max_val, method)
    return binary


def threshold_otsu(image):
    """
    Aplica limiarização automática pelo método de Otsu.
    Ideal quando o histograma tem dois picos bem definidos (fundo vs. objeto).
    Não precisa definir threshold manualmente.
    """
    _, binary = cv2.threshold(image, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def threshold_adaptive(image, block_size=11, C=2):
    """
    Aplica limiarização adaptativa — calcula o limiar localmente por região.
    - block_size: tamanho da vizinhança para calcular o limiar (deve ser ímpar)
    - C: constante subtraída da média local
    Útil quando a iluminação é irregular na imagem (ex: imagens médicas).
    """
    return cv2.adaptiveThreshold(image, 255,
                                 cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY,
                                 block_size, C)


def morphology_open(image, kernel_size=(5, 5), iterations=1):
    """
    Abertura morfológica: erosão seguida de dilatação.
    Remove pequenos ruídos brancos (objetos menores que o kernel).
    Mantém a forma geral dos objetos maiores.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel,
                            iterations=iterations)


def morphology_close(image, kernel_size=(5, 5), iterations=1):
    """
    Fechamento morfológico: dilatação seguida de erosão.
    Preenche buracos e gaps dentro de regiões brancas.
    Útil para fechar contornos abertos ou ligar regiões próximas.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel,
                            iterations=iterations)


def morphology_dilate(image, kernel_size=(3, 3), iterations=1):
    """
    Dilatação morfológica: expande as regiões brancas.
    Útil para engrossar bordas ou conectar regiões fragmentadas.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    return cv2.dilate(image, kernel, iterations=iterations)


def morphology_erode(image, kernel_size=(3, 3), iterations=1):
    """
    Erosão morfológica: reduz as regiões brancas.
    Útil para separar objetos conectados ou remover bordas finas.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    return cv2.erode(image, kernel, iterations=iterations)


def apply_mask(image, mask):
    """
    Aplica uma máscara binária sobre a imagem original.
    Pixels onde mask=255 são mantidos; onde mask=0 ficam pretos.
    Permite visualizar apenas a região segmentada na imagem colorida/original.
    """
    return cv2.bitwise_and(image, image, mask=mask)


def keep_largest_component(binary_image):
    """
    Mantém apenas o maior componente conectado da imagem binária.
    Remove pequenas ilhas de ruído, preservando a região principal de interesse.
    Útil quando a segmentação gera múltiplos blobs e só o maior importa.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_image, connectivity=8
    )
    if num_labels <= 1:
        return binary_image

    # Ignora o label 0 (fundo) e pega o maior componente
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    output = np.zeros_like(binary_image)
    output[labels == largest_label] = 255
    return output


def keep_region_of_interest_by_position(binary_image, region="bottom_right"):
    """
    Isola componentes conectados que estejam predominantemente
    na região espacial indicada.
    - region: "bottom_right", "top_left", "top_right", "bottom_left", "center"
    Útil para img3, onde a lesão está no canto inferior direito.
    """
    h, w = binary_image.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_image, connectivity=8
    )

    # Define os limites da região de interesse
    regions = {
        "bottom_right": (w // 2, h // 2, w, h),
        "top_left":     (0, 0, w // 2, h // 2),
        "top_right":    (w // 2, 0, w, h // 2),
        "bottom_left":  (0, h // 2, w // 2, h),
        "center":       (w // 4, h // 4, 3 * w // 4, 3 * h // 4),
    }
    x_min, y_min, x_max, y_max = regions[region]

    output = np.zeros_like(binary_image)
    for label in range(1, num_labels):
        cx, cy = centroids[label]
        if x_min <= cx <= x_max and y_min <= cy <= y_max:
            output[labels == label] = 255
    return output


# ============================
# Pipelines específicos por imagem
# ============================

def pipeline_img2(path: str):
    """
    Imagem 2 — Borda branca externa de uma imagem de TC.

    Estratégia:
      1. Cinza + equalização para realçar a borda branca circular
      2. Threshold de Otsu para separar o brilho da borda do fundo escuro
      3. Fechamento morfológico para preencher gaps na borda
      4. Mantém apenas o maior componente (a borda circular externa)
      5. Projeta a máscara sobre a imagem original
    """
    image  = load_image(path)
    gray   = convert_2_gray(image)

    # Equalização realça o anel branco externo em relação ao interior escuro
    equalized = equalize_image(gray)

    # Otsu separa automaticamente as regiões claras (borda) das escuras
    binary = threshold_otsu(equalized)

    # Fechamento preenche eventuais buracos no anel
    closed = morphology_close(binary, kernel_size=(9, 9), iterations=2)

    # Mantém só o maior componente (o anel externo é o maior blob branco)
    largest = keep_largest_component(closed)

    result = apply_mask(image, largest)

    show_multiple_images(
        [image, gray, equalized, binary, closed, largest, result],
        ["Original", "Cinza", "Equalizada",
         "Otsu", "Fechamento", "Maior Componente",
         "IMG2 — Borda TC"]
    )
    return result


def pipeline_img3(path: str):
    """
    Imagem 3 — Lesão interna mais clara no canto inferior direito.

    Estratégia:
      1. Cinza + blur para suavizar texturas irrelevantes
      2. Equalização para ampliar o contraste da lesão (mais clara que o entorno)
      3. Threshold alto (região muito branca) para isolar a lesão
      4. Abertura morfológica remove pequenos ruídos
      5. Filtra apenas componentes que estão no canto inferior direito
      6. Projeta sobre a imagem original
    """
    image    = load_image(path)
    gray     = convert_2_gray(image)
    blurred  = apply_blur(gray, kernel_size=(5, 5))

    # Equalização expande o contraste e destaca a lesão brilhante
    equalized = equalize_image(blurred)

    # Threshold alto: mantém apenas pixels muito brilhantes (a lesão)
    binary = threshold_binary(equalized, thresh=200)

    # Abertura remove pequenos pontos brancos espúrios
    opened = morphology_open(binary, kernel_size=(5, 5), iterations=1)

    # Filtra apenas os blobs que estão no canto inferior direito
    roi = keep_region_of_interest_by_position(opened, region="bottom_right")

    # Pequena dilatação para tornar a região mais visível
    dilated = morphology_dilate(roi, kernel_size=(5, 5), iterations=2)

    result = apply_mask(image, dilated)

    show_multiple_images(
        [image, gray, equalized, binary, opened, roi, result],
        ["Original", "Cinza", "Equalizada",
         "Threshold 200", "Abertura", "Canto Inf. Dir.",
         "IMG3 — Lesão"]
    )
    return result


def pipeline_img4(path: str):
    """
    Imagem 4 — Dois resultados:
      (A) Apenas flores brancas centrais
      (B) Flores brancas + folhas

    Estratégia resultado A (flores):
      1. Cinza + equalização para destacar as flores (muito brancas)
      2. Threshold alto → isola apenas pixels muito brilhantes (flores)
      3. Abertura remove pequenos ruídos
      4. Fechamento une pétalas fragmentadas
      5. Filtra componentes na região central

    Estratégia resultado B (flores + folhas):
      1. Trabalha no canal Verde (HSV ou BGR) onde folhas têm alto valor
      2. Threshold de Otsu no canal verde segmenta folhas + flores juntas
      3. Fechamento une a vegetação toda
      4. Une com a máscara de flores (resultado A) para garantir
         que flores estejam presentes
    """
    image = load_image(path)
    gray  = convert_2_gray(image)

    # ---------- Resultado A: Apenas flores brancas ----------
    equalized = equalize_image(gray)

    # Threshold alto: flores são os pixels mais brilhantes da imagem
    binary_flowers = threshold_binary(equalized, thresh=210)

    # Remove ruídos pequenos
    opened_flowers = morphology_open(binary_flowers,
                                     kernel_size=(5, 5), iterations=1)

    # Une pétalas que possam ter ficado separadas
    closed_flowers = morphology_close(opened_flowers,
                                      kernel_size=(9, 9), iterations=2)

    # Flores estão no centro da imagem
    flowers_roi = keep_region_of_interest_by_position(
        closed_flowers, region="center"
    )

    result_A = apply_mask(image, flowers_roi)

    # ---------- Resultado B: Flores + Folhas ----------
    # Canal verde do BGR realça a vegetação (folhas e flores claras)
    green_channel = image[:, :, 1]

    equalized_green = equalize_image(green_channel)

    # Otsu no canal verde segmenta toda vegetação clara
    binary_vegetation = threshold_otsu(equalized_green)

    # Fecha lacunas entre folhas
    closed_vegetation = morphology_close(binary_vegetation,
                                         kernel_size=(11, 11), iterations=2)

    # Une a vegetação com as flores (OR das máscaras)
    combined_mask = cv2.bitwise_or(closed_vegetation, flowers_roi)

    # Fecha buracos finais
    final_mask = morphology_close(combined_mask,
                                  kernel_size=(7, 7), iterations=1)

    result_B = apply_mask(image, final_mask)

    # Exibe resultado A
    show_multiple_images(
        [image, equalized, binary_flowers, opened_flowers,
         flowers_roi, result_A],
        ["Original", "Equalizada", "Threshold 210",
         "Abertura", "ROI Central",
         "IMG4-A — Só Flores"]
    )

    # Exibe resultado B
    show_multiple_images(
        [image, green_channel, equalized_green, binary_vegetation,
         closed_vegetation, final_mask, result_B],
        ["Original", "Canal Verde", "Equalizado",
         "Otsu Vegetação", "Fechamento",
         "Máscara Final",
         "IMG4-B — Flores + Folhas"]
    )

    return result_A, result_B


def pipeline_img5(path: str):
    """
    Imagem 5 — Região branca central (gato).

    Estratégia:
      1. Cinza + blur suave para preservar a mancha branca
      2. Equalização para realçar o contraste branco do gato vs. entorno
      3. Threshold alto para capturar apenas a região muito branca
      4. Fechamento para unir a mancha branca (pelo do gato tem textura)
      5. Mantém o maior componente (o corpo branco central é o maior blob)
      6. Erosão leve para refinar bordas e remover fios soltos
      7. Projeta sobre a imagem original
    """
    image    = load_image(path)
    gray     = convert_2_gray(image)
    blurred  = apply_blur(gray, kernel_size=(3, 3))

    # Equalização amplifica o branco do gato
    equalized = equalize_image(blurred)

    # Threshold alto: o gato é a região mais branca
    binary = threshold_binary(equalized, thresh=200)

    # Fecha a textura do pelo (pelos criam gaps na máscara)
    closed = morphology_close(binary, kernel_size=(11, 11), iterations=3)

    # O gato branco central é o maior componente
    largest = keep_largest_component(closed)

    # Erosão leve para remover pelos soltos nas bordas
    refined = morphology_erode(largest, kernel_size=(5, 5), iterations=1)

    result = apply_mask(image, refined)

    show_multiple_images(
        [image, gray, equalized, binary, closed, largest, refined, result],
        ["Original", "Cinza", "Equalizada",
         "Threshold 200", "Fechamento",
         "Maior Componente", "Erosão Final",
         "IMG5 — Gato"]
    )
    return result


# ============================
# Execução
# ============================

resultado_img2 = pipeline_img2("img2.png")
resultado_img3 = pipeline_img3("img3.png")
resultado_img4_A, resultado_img4_B = pipeline_img4("img4.png")
resultado_img5 = pipeline_img5("img5.png")