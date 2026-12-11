import os

agents_dir = r'c:\Users\Selin\Desktop\autonomous-ds-agent\agents'
old = 'model: str = "gemini-2.0-flash"'
new = 'model: str = "gpt-4o"'

for fname in os.listdir(agents_dir):
    if fname.endswith('.py'):
        fpath = os.path.join(agents_dir, fname)
        with open(fpath, 'r', encoding='utf-8') as f:
            content = f.read()
        new_content = content.replace(old, new)
        if new_content != content:
            with open(fpath, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print(f'Updated: {fname}')
        else:
            print(f'No change: {fname}')
