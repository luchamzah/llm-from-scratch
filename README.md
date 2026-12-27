# llm-from-scratch
A small character-level language model implemented from scratch with the Python standard library.

## Run

Train on the built-in text and generate 200 characters:

```bash
python3 llm.py --seed 42 --length 200
```

Train on a text file and control sampling:

```bash
python3 llm.py --file some-text.txt --start "from " --temperature 0.8 --seed 42
```

Save and load a model:

```bash
python3 llm.py --text "hello from scratch" --save model.json
python3 llm.py --load model.json --start "h" --length 50 --seed 7
```

Measure perplexity on held-out text:

```bash
python3 llm.py --text "hello from scratch" --perplexity "hello"
```
