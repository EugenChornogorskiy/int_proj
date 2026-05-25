import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk 
import torch
from torchvision import transforms
import joblib
import re
from nltk.corpus import stopwords 
from int_proj.proj.src.animals.model import CNNClassifier
from int_proj.proj.src.starwars.model import StarWarsClassifier
from int_proj.proj.src.starwars_transfer.model import StarWarsClassifiertrans


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

root = tk.Tk()
root.title("AI Classifier")
root.geometry("1200x700")

selected_model = tk.StringVar(value="")

animal_classes = [
    "cat", "dog", "elephant",
    "horse", "lion"
] 
starwars_classes = [
    "Captain Phasma", "Cassian Andor", "Chewbacca",
    "Dark Sidious", "Darth Maul", "Darth Vader",
    "Finn (FN-2187)", "General Grievous",
    "General Hux", "Grand Moff Tarkin",
    "Greedo", "Han Solo", "Jabba the Hutt",
    "Jango Fett", "Jar Jar Binks",
    "Jyn Erso", "K-2SO", "Kenobi",
    "Kylo Ren", "Lando Calrissian",
    "Luke Skywalker", "Mace Windu",
    "Maz Kanata", "Nien Nunb",
    "Obi-Wan", "Orson Krennic",
    "Padmé Amidala", "Poe Dameron",
    "Princess Leia Organa", "Qi'ra",
    "Qui-Gon Jinn", "R2-D2", "Rey",
    "Rose Tico", "Saw Gerrera",
    "Supreme Leader Snoke",
    "Tobias Beckett",
    "Vice-Admiral Holdo",
    "Watto", "Wedge Antilles",
    "Wicket W. Warrick", "Yoda"
]

current_model = None
current_classes = None 

sentiment_model = joblib.load(
    "src/steamReviews/sentiment_model.pkl"
) 
vectorizer = joblib.load(
    "src/steamReviews/tfidf_vectorizer.pkl"
) 
stop_words = set(stopwords.words("english")) 

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)

    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words) 

def analyze_review():
    review = review_input.get(
        "1.0",
        tk.END
    ).strip()

    if not review:
        review_result.config(
            text="Enter review"
        )
        return

    cleaned = clean_text(review)

    vector = vectorizer.transform(
        [cleaned]
    )

    prediction = sentiment_model.predict(
        vector
    )[0]

    result = prediction

    review_result.config(
        text=f"\n{result}"
    )
 
def load_model(model_type):

    global current_model
    global current_classes

    if model_type == "animals":
        model = CNNClassifier()

        model.load_state_dict(
            torch.load(
                "src/animals/animals.pth",
                map_location=DEVICE
            )
        )

        current_classes = animal_classes

    elif model_type == "starwars":
        model = StarWarsClassifier()

        model.load_state_dict(
            torch.load(
                "src/starwars/starwars.pth",
                map_location=DEVICE
            )
        )

        current_classes = starwars_classes

    elif model_type == "starwars_transfer":
        model = StarWarsClassifiertrans()

        model.load_state_dict(
            torch.load(
                "src/starwars_transfer/starwars_transfer.pth",
                map_location=DEVICE
            )
        )

        current_classes = starwars_classes

    model.to(DEVICE)
    model.eval()

    current_model = model

    selected_model.set(model_type)

    selected_model_label.config(
        text=f"Selected model: {model_type}"
    ) 

def get_transform():

    if (
        selected_model.get() == "animals"
        or selected_model.get() == "starwars"
    ):
        return transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ]) 

def predict(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")

    transform = get_transform()

    tensor = transform(image)\
        .unsqueeze(0)\
        .to(DEVICE)

    with torch.no_grad():

        output = current_model(
            tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            1
        )

    predicted_class = current_classes[
        predicted.item()
    ]

    confidence = (
        confidence.item() * 100
    )

    return predicted_class, confidence
 
def upload_image():

    if current_model is None:
        result_label.config(
            text="Choose model first"
        )
        return

    file_path = filedialog.askopenfilename(
        filetypes=[
            (
                "Images",
                "*.png *.jpg *.jpeg *.webp"
            )
        ]
    )

    if not file_path:
        return

    image = Image.open(file_path)

    preview = image.copy()
    preview.thumbnail((300, 300))

    preview = ImageTk.PhotoImage(
        preview
    )

    image_label.config(
        image=preview
    )

    image_label.image = preview

    result, confidence = predict(
        file_path
    )

    result_label.config(
        text=(
            f"{result}\n"
            f"Confidence: "
            f"{confidence:.2f}%"
        )
    )
 
main_frame = tk.Frame(root)
main_frame.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=20
)

left_frame = tk.Frame(
    main_frame,
    relief="groove",
    bd=2
)

left_frame.pack(
    side="left",
    fill="both",
    expand=True,
    padx=10
)

right_frame = tk.Frame(
    main_frame,
    relief="groove",
    bd=2
)

right_frame.pack(
    side="right",
    fill="both",
    expand=True,
    padx=10
) 
tk.Label(
    left_frame,
    text="Image Classification",
    font=("Arial", 18, "bold")
).pack(pady=10)

selected_model_label = tk.Label(
    left_frame,
    text="Selected model: None",
    font=("Arial", 12)
)

selected_model_label.pack()

tk.Button(
    left_frame,
    text="Animals Model",
    command=lambda:
    load_model("animals"),
    width=20
).pack(pady=5)

tk.Button(
    left_frame,
    text="StarWars CNN",
    command=lambda:
    load_model("starwars"),
    width=20
).pack(pady=5)

tk.Button(
    left_frame,
    text="StarWars Transfer",
    command=lambda:
    load_model("starwars_transfer"),
    width=20
).pack(pady=5)

tk.Button(
    left_frame,
    text="Upload Image",
    command=upload_image,
    font=("Arial", 14)
).pack(pady=15)

image_label = tk.Label(
    left_frame
)

image_label.pack(pady=10)

result_label = tk.Label(
    left_frame,
    text="",
    font=("Arial", 16, "bold")
)

result_label.pack(pady=10)
 
tk.Label(
    right_frame,
    text="Review Sentiment",
    font=("Arial", 18, "bold")
).pack(pady=10)

review_input = tk.Text(
    right_frame,
    width=45,
    height=15,
    font=("Arial", 12)
)

review_input.pack(
    padx=20,
    pady=20
)

tk.Button(
    right_frame,
    text="Analyze Review",
    command=analyze_review,
    font=("Arial", 14)
).pack()

review_result = tk.Label(
    right_frame,
    text="",
    font=("Arial", 18, "bold")
)

review_result.pack(pady=20)

root.mainloop()