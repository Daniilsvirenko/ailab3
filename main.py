# ==============================================================================
# AUTOMATED GRID SEARCH + WORD REPORT GENERATOR
# ==============================================================================
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv2D, MaxPool2D, Flatten, BatchNormalization, Input
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.optimizers.schedules import CosineDecay
from tensorflow.keras.utils import to_categorical

# ПОПЫТКА ИМПОРТА БИБЛИОТЕКИ WORD
try:
    from docx import Document
    from docx.shared import Inches
    from docx.enum.text import WD_BREAK
except ImportError:
    print("ОШИБКА: Не установлена библиотека python-docx.")
    print("Пожалуйста, выполните команду: pip install python-docx")
    exit()

# Global Constants
N_CLASSES = 10
INPUT_SHAPE = (28, 28, 1)
BATCH_SIZE = 128
EPOCHS = 12  # Оптимизировано для скорости

# Logging
experiment_log = []

# ==============================================================================
# 1. SETUP & HELPER FUNCTIONS
# ==============================================================================
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
X_train = np.expand_dims(X_train, axis=-1)
X_test = np.expand_dims(X_test, axis=-1)
Y_train = to_categorical(y_train, N_CLASSES)
Y_test = to_categorical(y_test, N_CLASSES)


def save_plot(fig, folder, name):
    path = os.path.join(folder, f"{name}.png")
    fig.savefig(path, format='png')
    plt.close(fig)
    return path


def build_model(layers, planes, dropout_rate):
    model = Sequential()
    model.add(Input(shape=INPUT_SHAPE))
    for i in range(layers):
        filters = planes * (2 ** i)
        model.add(Conv2D(filters, kernel_size=3, activation='relu', padding='same'))
        if i > 0: model.add(Conv2D(filters, kernel_size=3, activation='relu', padding='same'))
        model.add(BatchNormalization())
        model.add(MaxPool2D(pool_size=2 if i < 2 else 1))
        model.add(Dropout(dropout_rate))
    model.add(Flatten())
    model.add(Dropout(dropout_rate))
    model.add(Dense(128, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dense(N_CLASSES, activation='softmax'))
    return model


def run_experiment(config, run_name, phase_name):
    print(f"Running: {run_name}...")
    save_dir = os.path.join('./results', run_name)
    os.makedirs(save_dir, exist_ok=True)

    model = build_model(config['layers'], config['planes'], config['dropout'])

    if config['schedule']:
        lr = CosineDecay(initial_learning_rate=config['lr'], decay_steps=EPOCHS * (len(X_train) // BATCH_SIZE))
    else:
        lr = config['lr']

    optimizer = SGD(learning_rate=lr, momentum=config['momentum'])
    model.compile(loss='categorical_crossentropy', metrics=['accuracy'], optimizer=optimizer)

    history = model.fit(X_train, Y_train, validation_split=0.1,
                        batch_size=BATCH_SIZE, epochs=EPOCHS, verbose=0)

    # Save Loss Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history.history['loss'], label='Train')
    ax.plot(history.history['val_loss'], label='Val')
    ax.set_title(f"Loss: {run_name}")
    ax.legend()
    img_path = save_plot(fig, save_dir, "loss_history")

    val_acc = max(history.history['val_accuracy'])

    experiment_log.append({
        'name': run_name,
        'phase': phase_name,
        'config': config.copy(),
        'acc': val_acc,
        'img': img_path
    })

    return model, val_acc


# ==============================================================================
# 2. AUTOMATED WORKFLOW
# ==============================================================================
current_best_config = {'layers': 2, 'planes': 15, 'lr': 0.01, 'momentum': 0.0, 'schedule': False, 'dropout': 0.0}
best_model_global = None
best_acc_global = 0.0

# PHASE 1: TOPOLOGY
topology_options = [{'layers': 1, 'planes': 15}, {'layers': 2, 'planes': 15}, {'layers': 3, 'planes': 15},
                    {'layers': 2, 'planes': 30}]
best_acc_phase = 0
for topo in topology_options:
    cfg = current_best_config.copy()
    cfg.update(topo)
    _, acc = run_experiment(cfg, f"P1_L{topo['layers']}_P{topo['planes']}", "Phase 1: Topology Optimization")
    if acc > best_acc_phase:
        best_acc_phase = acc
        current_best_config.update(topo)

# PHASE 2: LR
lr_options = [0.001, 0.01, 0.1]
mom_options = [0.0, 0.9]
best_acc_phase = 0
for lr in lr_options:
    for mom in mom_options:
        cfg = current_best_config.copy()
        cfg.update({'lr': lr, 'momentum': mom})
        _, acc = run_experiment(cfg, f"P2_LR{lr}_Mom{mom}", "Phase 2: Learning Rate Optimization")
        if acc > best_acc_phase:
            best_acc_phase = acc
            current_best_config.update({'lr': lr, 'momentum': mom})

current_best_config['schedule'] = True

# PHASE 3: DROPOUT
drop_options = [0.2, 0.4, 0.5]
for drop in drop_options:
    cfg = current_best_config.copy()
    cfg.update({'dropout': drop})
    model, acc = run_experiment(cfg, f"P3_Drop{drop}", "Phase 3: Dropout Regularization")
    if acc > best_acc_global:
        best_acc_global = acc
        current_best_config.update({'dropout': drop})
        best_model_global = model

# FINAL EVALUATION
final_dir = os.path.join('./results', 'FINAL_BEST')
os.makedirs(final_dir, exist_ok=True)
y_pred = np.argmax(best_model_global.predict(X_test), axis=1)
y_true = np.argmax(Y_test, axis=1)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6, 6))
ConfusionMatrixDisplay(cm, display_labels=range(10)).plot(cmap='Greys', ax=ax, values_format='d')
cm_path = save_plot(fig, final_dir, 'confusion_matrix')
report_text = classification_report(y_true, y_pred, digits=4)

# ==============================================================================
# 3. WORD REPORT GENERATION (DOCX)
# ==============================================================================
print("\nGenerating Word Report...")
doc = Document()
doc.add_heading('AI Exercise 3: Handwritten OCR Report', 0)

doc.add_paragraph(f'Best Global Accuracy Achieved: {best_acc_global:.4f}')
doc.add_paragraph(f'Winning Configuration: {current_best_config}')

# SECTION: FINAL EVALUATION
doc.add_heading('1. Final Model Evaluation (Task 7)', level=1)
doc.add_paragraph(
    'Below is the confusion matrix and accuracy report for the best performing model on the test dataset.')
doc.add_picture(cm_path, width=Inches(5))
doc.add_heading('Classification Report:', level=2)
doc.add_paragraph(report_text)
doc.add_paragraph(
    'ANALYSIS (Write here): Evaluate the final accuracy and confusion matrix. Which digits were confused most often?')

# SECTION: EXPERIMENTS
doc.add_page_break()
doc.add_heading('2. Experimental Process (Tasks 1-6)', level=1)

current_phase = ""
for exp in experiment_log:
    # Phase Header
    if exp['phase'] != current_phase:
        doc.add_heading(exp['phase'], level=2)
        current_phase = exp['phase']

    # Experiment Details
    p = doc.add_paragraph()
    runner = p.add_run(f"Experiment: {exp['name']}")
    runner.bold = True

    doc.add_paragraph(f"Config: {exp['config']}")
    doc.add_paragraph(f"Validation Accuracy: {exp['acc']:.4f}")

    # Image
    if os.path.exists(exp['img']):
        doc.add_picture(exp['img'], width=Inches(4.5))

    # Placeholder for student analysis
    analysis_p = doc.add_paragraph()
    run = analysis_p.add_run(
        "[ANALYSIS REQUIRED: Write observations about the loss curve here. Does it converge? Is there overfitting?]")
    run.font.color.rgb = docx.shared.RGBColor(255, 0, 0) if 'docx' in globals() else None  # Red text helper

    doc.add_paragraph("-" * 50)

# Save
output_path = './results/REPORT.docx'
doc.save(output_path)
print(f"\nSUCCESS! Word document saved to: {output_path}")
print("Open this file and fill in your analysis for each section.")