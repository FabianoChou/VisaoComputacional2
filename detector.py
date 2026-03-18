import cv2
from ultralytics import YOLO
from collections import Counter

# Carrega o modelo
modelo = YOLO('yolov8n.pt')

# 1. Adicionado CAP_DSHOW para evitar erro de MSMF no Windows
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Force a resolução para 640x480 (mais estável para testes)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Force o formato de compressão MJPG (ajuda muito com glitches)
camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

print("Iniciando a câmera... Pressione q para sair")

while True:
    sucesso, frame = camera.read()
    
    if not sucesso:
        print("Erro ao acessar a câmera!")
        break

    # 2. Corrigido: 'frame' em minúsculo e 'stream=True' para performance
    resultados = modelo(frame)
    
    itens_frame = []
    frame_anotado = frame

    for r in resultados:
        frame_anotado = r.plot()  # Desenha as caixas do YOLO
        classes_ids = r.boxes.cls.tolist()
        nomes = r.names
        for cls_id in classes_ids:
            itens_frame.append(nomes[int(cls_id)])

    # Contagem dos itens
    contagem = Counter(itens_frame)
    y_pos = 40
    
    # Desenha o fundo do contador
    cv2.rectangle(frame_anotado, (10, 10), (350, 150), (0, 0, 0), -1)

    for item, quantidade in contagem.items():
        texto_contagem = f"{item}: {quantidade} unidades"
        # 3. Corrigido: putText com 'p' minúsculo
        cv2.putText(frame_anotado, texto_contagem, (20, y_pos), 
                    cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 2)
        y_pos += 30

    cv2.imshow("Contador de itens", frame_anotado)

    # 4. Corrigido: waitKey com 'K' maiúsculo
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()