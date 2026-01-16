import json
import os
from collections import Counter
from tqdm import tqdm
import argparse

ANNOTATIONS_FILE = 'annotations/v2_mscoco_train2014_annotations.json'
QUESTIONS_FILE = 'annotations/v2_OpenEnded_mscoco_train2014_questions.json'
IMAGE_DIR = 'images/train2014'
OUTPUT_FILE = 'vqa_processed.json'

def get_image_path(image_id, image_dir):
    padded_id = str(image_id).zfill(12)
    filename = f"COCO_train2014_{padded_id}.jpg"
    return os.path.join(image_dir, filename)

def find_most_common_answer(answers_list):
    answer_texts = [ans['answer'] for ans in answers_list]
    counts = Counter(answer_texts)
    return counts.most_common(1)[0][0]

def main():
    print("Starting VQA data preprocessing...")

    parser = argparse.ArgumentParser(description="VQA v2 Preprocessing Script")
    parser.add_argument('--questions', type=str, default=QUESTIONS_FILE,
                        help='Path to VQA v2 questions JSON file.')
    parser.add_argument('--annotations', type=str, default=ANNOTATIONS_FILE,
                        help='Path to VQA v2 annotations JSON file.')
    parser.add_argument('--imagedir', type=str, default=IMAGE_DIR,
                        help='Path to MS COCO train2014 image directory.')
    parser.add_argument('--output', type=str, default=OUTPUT_FILE,
                        help='Path to save the processed JSON file.')
    args = parser.parse_args()

    if not os.path.exists(args.questions):
        print(f"Error: Questions file not found at {args.questions}")
        return
    if not os.path.exists(args.annotations):
        print(f"Error: Annotations file not found at {args.annotations}")
        return
    if not os.path.isdir(args.imagedir):
        print(f"Error: Image directory not found at {args.imagedir}")
        return

    print(f"Loading questions from {args.questions}...")
    with open(args.questions, 'r') as f:
        data_questions = json.load(f)

    print(f"Loading annotations from {args.annotations}...")
    with open(args.annotations, 'r') as f:
        data_annotations = json.load(f)

    print("Creating annotation map...")
    annotation_map = {}
    for ann in data_annotations['annotations']:
        annotation_map[ann['question_id']] = ann

    processed_dataset = []
    total_questions = len(data_questions['questions'])
    print(f"Processing all {total_questions} questions... (NO LIMITS)")

    for q in tqdm(data_questions['questions']):
        question_id = q['question_id']
        image_id = q['image_id']
        question_text = q['question']

        if question_id not in annotation_map:
            continue

        image_path = get_image_path(image_id, args.imagedir)

        if not os.path.exists(image_path):
            continue

        answers_list = annotation_map[question_id]['answers']
        ground_truth_answer = find_most_common_answer(answers_list)

        processed_dataset.append({
            'question_id': question_id,
            'image_id': image_id,
            'image_path': image_path,
            'question': question_text,
            'answer': ground_truth_answer
        })

    print(f"\nSuccessfully processed {len(processed_dataset)} entries.")
    print(f"Saving processed data to {args.output}...")

    with open(args.output, 'w') as f:
        json.dump(processed_dataset, f, indent=4)

    print("\nPreprocessing complete!")
    print(f"Your processed file is ready: {args.output}")

if __name__ == "__main__":
    main()