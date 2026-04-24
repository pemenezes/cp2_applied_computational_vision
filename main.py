import cv2
import matplotlib.pyplot as plt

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

# Função para carregar uma imagem
def load_image(path: str):
    image = cv2.imread(path)

    if image is None:
        raise ValueError("Imagem não encontrada")
    return image

def convert_2_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# Função para mostrar a imagem usando Matplotlib
def show_image (image , title = "Imagem"):
    plt.imshow(image, cmap='gray') # Exibe a imagem usando Matplotlib. cmap='gray' para escala de cinza.
    plt.title(title)
    plt.axis('off')
    plt.show()


# Função para plotar o histograma da imagem
def plot_histogram(image, title = "Histograma"):
    plt.hist(image.ravel(), bins=256, range=[0, 256]) # Plota o histograma da imagem. ravel() achata a imagem em um array 1D.
    plt.title("Histograma de intensidade")
    plt.xlabel("Intensidade de pixel")
    plt.ylabel("Quantidade de pixels")
    plt.show()

# Função para ajuste de brilho e contraste
def adjust_brightness_contrast(image, alpha = 1.0, beta = 0):
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

# Função para equalizar a imagem
def equalize_image (image):
    return cv2.equalizeHist(image)

# Função para calcular métricas simples da imagem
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

    
def threshold_otsu(image):
    """
    Aplica limiarização automática pelo método de Otsu.
    Ideal quando o histograma tem dois picos bem definidos (fundo vs. objeto).
    Não precisa definir threshold manualmente.
    """
    _, binary = cv2.threshold(image, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

def apply_mask(image, mask):
    """
    Aplica uma máscara binária sobre a imagem original.
    Pixels onde mask=255 são mantidos; onde mask=0 ficam pretos.
    Permite visualizar apenas a região segmentada na imagem colorida/original.
    """
    return cv2.bitwise_and(image, image, mask=mask)


# ----------------------------------------------------------

if __name__ == "__main__":
    img = load_image("img2.png")
    print("Shape imagem colorida:", img.shape)
    print(img)

    # Converte para a escala de cinza
    gray = convert_2_gray(img)
    print("Shape imagem grayscale:", gray.shape)

    # Mostra a imagem em escala de cinza e plota o histograma
    #show_image(gray, "Imagem Original (Gray)")
    #plot_histogram(gray)

    # Calcula métricas de brilho e contraste originais

    brightness, contrast = calculate_metrics(gray)
    print("--- MÉTRICAS ORIGINAIS ---")
    print("Brilho médio: ", brightness)
    print("Contraste (desvio padrão): ", contrast)



# Ajusta o brilho e contraste da imagem
    adjusted = adjust_brightness_contrast(gray, alpha=1.3, beta=30)
    #show_image(adjusted, "Brilho e Contraste Ajustados")
    #plot_histogram(adjusted)


# Calcula métricas após ajuste
    brightness_adj, contrast_adj = calculate_metrics(adjusted)
    print("\n--- MÉTRICAS APÓS AJUSTE ---")
    print("Brilho médio: ", brightness_adj)
    print("Contraste (desvio padrão): ", contrast_adj)

# Equaliza a imagem e mostra o resultado
    equalized = equalize_image(adjusted)
    #show_image(equalized, "Imagem Equalizada")
    #plot_histogram(equalized)

# Calcula métricas após equalização
    brightness_eq, contrast_eq = calculate_metrics(equalized)
    print("\n--- MÉTRICAS APÓS EQUALIZAÇÃO ---")
    print("Brilho médio: ", brightness_eq)
    print("Contraste (desvio padrão): ", contrast_eq)

    binary = threshold_binary(equalized, thresh=210)

    final = apply_mask(img, binary)

    show_multiple_images(
        [gray, adjusted, equalized, binary, final],
        ["Escala de cinza", "Ajustado", "Equalizado", "Threshold aplicado aplicado", "Final"]
    )



if __name__ == "__main__":
    img = load_image("img3.png")
    print("Shape imagem colorida:", img.shape)
    print(img)

    # Converte para a escala de cinza
    gray = convert_2_gray(img)
    print("Shape imagem grayscale:", gray.shape)

    # Mostra a imagem em escala de cinza e plota o histograma
    #show_image(gray, "Imagem Original (Gray)")
    #plot_histogram(gray)

    # Calcula métricas de brilho e contraste originais

    brightness, contrast = calculate_metrics(gray)
    print("--- MÉTRICAS ORIGINAIS ---")
    print("Brilho médio: ", brightness)
    print("Contraste (desvio padrão): ", contrast)



# Ajusta o brilho e contraste da imagem
    adjusted = adjust_brightness_contrast(gray, alpha=1.3, beta=30)
    #show_image(adjusted, "Brilho e Contraste Ajustados")
    #plot_histogram(adjusted)


# Calcula métricas após ajuste
    brightness_adj, contrast_adj = calculate_metrics(adjusted)
    print("\n--- MÉTRICAS APÓS AJUSTE ---")
    print("Brilho médio: ", brightness_adj)
    print("Contraste (desvio padrão): ", contrast_adj)

# Equaliza a imagem e mostra o resultado
    equalized = equalize_image(adjusted)
    #show_image(equalized, "Imagem Equalizada")
    #plot_histogram(equalized)

# Calcula métricas após equalização
    brightness_eq, contrast_eq = calculate_metrics(equalized)
    print("\n--- MÉTRICAS APÓS EQUALIZAÇÃO ---")
    print("Brilho médio: ", brightness_eq)
    print("Contraste (desvio padrão): ", contrast_eq)

    binary = threshold_binary(equalized, thresh=225)

    final = apply_mask(img, binary)

    show_multiple_images(
        [gray, adjusted, equalized, binary, final],
        ["Escala de cinza", "Ajustado", "Equalizado", "Threshold aplicado aplicado", "Final"]
    )



if __name__ == "__main__":
    img = load_image("img4.png")
    print("Shape imagem colorida:", img.shape)
    print(img)

    # Converte para a escala de cinza
    gray = convert_2_gray(img)
    print("Shape imagem grayscale:", gray.shape)

    # Mostra a imagem em escala de cinza e plota o histograma
    #show_image(gray, "Imagem Original (Gray)")
    #plot_histogram(gray)

    # Calcula métricas de brilho e contraste originais

    brightness, contrast = calculate_metrics(gray)
    print("--- MÉTRICAS ORIGINAIS ---")
    print("Brilho médio: ", brightness)
    print("Contraste (desvio padrão): ", contrast)



# Ajusta o brilho e contraste da imagem
    adjusted = adjust_brightness_contrast(gray, alpha=1.3, beta=30)
    #show_image(adjusted, "Brilho e Contraste Ajustados")
    #plot_histogram(adjusted)


# Calcula métricas após ajuste
    brightness_adj, contrast_adj = calculate_metrics(adjusted)
    print("\n--- MÉTRICAS APÓS AJUSTE ---")
    print("Brilho médio: ", brightness_adj)
    print("Contraste (desvio padrão): ", contrast_adj)

# Equaliza a imagem e mostra o resultado
    equalized = equalize_image(adjusted)
    #show_image(equalized, "Imagem Equalizada")
    #plot_histogram(equalized)

# Calcula métricas após equalização
    brightness_eq, contrast_eq = calculate_metrics(equalized)
    print("\n--- MÉTRICAS APÓS EQUALIZAÇÃO ---")
    print("Brilho médio: ", brightness_eq)
    print("Contraste (desvio padrão): ", contrast_eq)

    binary = threshold_binary(equalized, thresh=225)

    final = apply_mask(img, binary)

    show_multiple_images(
        [gray, adjusted, equalized, binary, final],
        ["Escala de cinza", "Ajustado", "Equalizado", "Threshold aplicado aplicado", "Final"]
    )


if __name__ == "__main__":
    img = load_image("img5.png")
    print("Shape imagem colorida:", img.shape)
    print(img)

    # Converte para a escala de cinza
    gray = convert_2_gray(img)
    print("Shape imagem grayscale:", gray.shape)

    # Mostra a imagem em escala de cinza e plota o histograma
    #show_image(gray, "Imagem Original (Gray)")
    #plot_histogram(gray)

    # Calcula métricas de brilho e contraste originais

    brightness, contrast = calculate_metrics(gray)
    print("--- MÉTRICAS ORIGINAIS ---")
    print("Brilho médio: ", brightness)
    print("Contraste (desvio padrão): ", contrast)



# Ajusta o brilho e contraste da imagem
    adjusted = adjust_brightness_contrast(gray, alpha=1.3, beta=30)
    #show_image(adjusted, "Brilho e Contraste Ajustados")
    #plot_histogram(adjusted)


# Calcula métricas após ajuste
    brightness_adj, contrast_adj = calculate_metrics(adjusted)
    print("\n--- MÉTRICAS APÓS AJUSTE ---")
    print("Brilho médio: ", brightness_adj)
    print("Contraste (desvio padrão): ", contrast_adj)

# Equaliza a imagem e mostra o resultado
    equalized = equalize_image(adjusted)
    #show_image(equalized, "Imagem Equalizada")
    #plot_histogram(equalized)

# Calcula métricas após equalização
    brightness_eq, contrast_eq = calculate_metrics(equalized)
    print("\n--- MÉTRICAS APÓS EQUALIZAÇÃO ---")
    print("Brilho médio: ", brightness_eq)
    print("Contraste (desvio padrão): ", contrast_eq)

    binary = threshold_binary(equalized, thresh=190)

    final = apply_mask(img, binary)

    show_multiple_images(
        [gray, adjusted, equalized, binary, final],
        ["Escala de cinza", "Ajustado", "Equalizado", "Threshold aplicado aplicado", "Final"]
    )