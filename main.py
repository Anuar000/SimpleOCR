import tkinter as tk
from tkinter import *
import cv2
import numpy as np
from PIL import Image, ImageGrab
from keras.models import load_model
import imutils

#Загружаем обученную модель и LabelBinarizer
model = load_model("myhandwriting_modelv2.keras")   # твоя обученная CNN
import pickle
LB = pickle.load(open("label_binarizer.pkl", "rb"))

# Настройка окна
window = tk.Tk()
window.title("Распознавание рукописного текста")
window.geometry("400x400")

lastx, lasty = None, None
image_number = 0

# Canvas для рисования
canvas = Canvas(window, width=300, height=300, bg='white')
canvas.pack(pady=10)

def clear_canvas():
    canvas.delete("all")

def activate_paint(event):
    global lastx, lasty
    lastx, lasty = event.x, event.y

def draw(event):
    global lastx, lasty
    x, y = event.x, event.y
    canvas.create_line((lastx, lasty, x, y), width=8, fill='black', capstyle=ROUND, smooth=True)
    lastx, lasty = x, y

canvas.bind('<Button-1>', activate_paint)
canvas.bind('<B1-Motion>', draw)

def recognize():
    # Сохраняем область рисования
    x = window.winfo_rootx() + canvas.winfo_x()
    y = window.winfo_rooty() + canvas.winfo_y()
    x1 = x + canvas.winfo_width()
    y1 = y + canvas.winfo_height()

    img = ImageGrab.grab().crop((x, y, x1, y1))
    img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # Преобразуем в оттенки серого и бинаризуем
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, thresh1 = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    dilated = cv2.dilate(thresh1, None, iterations=2)

    cnts = cv2.findContours(dilated.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    # Сортируем контуры слева направо
    def sort_contours(cnts):
        boundingBoxes = [cv2.boundingRect(c) for c in cnts]
        (cnts, boundingBoxes) = zip(*sorted(zip(cnts, boundingBoxes), key=lambda b:b[1][0]))
        return cnts

    cnts = sort_contours(cnts)

    letters = []
    for c in cnts:
        if cv2.contourArea(c) > 50:
            (x, y, w, h) = cv2.boundingRect(c)
            roi = gray[y:y+h, x:x+w]
            thresh = cv2.resize(roi, (32, 32), interpolation=cv2.INTER_CUBIC)
            thresh = thresh.astype("float32") / 255.0
            thresh = np.expand_dims(thresh, axis=-1)
            thresh = thresh.reshape(1, 32, 32, 1)

            ypred = model.predict(thresh)
            ypred = LB.inverse_transform(ypred)
            letters.append(ypred[0])

    print("Распознано букв:", letters)
    result = ''.join(letters)
    result_label.config(text=f"Распознанное слово: {result}")

btn_recognize = Button(window, text="Распознать", command=recognize)
btn_recognize.pack(pady=5)

btn_clear = Button(window, text="Очистить", command=clear_canvas)
btn_clear.pack(pady=5)

result_label = Label(window, text="", font=("Helvetica", 16))
result_label.pack(pady=10)

window.mainloop()
