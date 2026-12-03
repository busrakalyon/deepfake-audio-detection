import os

def create_protocol(root_dir, partition, output_file):
    lines = []
    partition_dir = os.path.join(root_dir, partition)

    # real (bonafide)
    real_dir = os.path.join(partition_dir, 'real')
    if os.path.exists(real_dir):
        for f in os.listdir(real_dir):
            if f.endswith('.wav'):
                fname = f[:-4] # remove .wav
                # Format: speaker_id audio_file_name system_id - key
                lines.append(f"FoR real_{fname} - - bonafide")

    # fake (spoof)
    fake_dir = os.path.join(partition_dir, 'fake')
    if os.path.exists(fake_dir):
        for f in os.listdir(fake_dir):
            if f.endswith('.wav'):
                fname = f[:-4] # remove .wav
                lines.append(f"FoR fake_{fname} - - spoof")

    with open(output_file, 'w') as out:
        out.write('\n'.join(lines))

if __name__ == "__main__":
    root = r"data/raw/for_original_2s"
    output_base = os.path.join(os.path.dirname(__file__), "protocols")

    os.makedirs(output_base, exist_ok=True)

    create_protocol(root, 'training', os.path.join(output_base, 'for_train.txt'))
    create_protocol(root, 'validation', os.path.join(output_base, 'for_dev.txt'))
    create_protocol(root, 'testing', os.path.join(output_base, 'for_eval.txt'))

    print("Protocol files updated to 2-second dataset paths.")
