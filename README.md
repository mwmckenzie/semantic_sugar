# Semantic Sugar

A word game about meaning. Guess the secret word, and every guess gets a temperature, from *frozen solid* to *on fire*. 500 puzzles, no daily limit.

**[Play it in your browser](https://mwmckenzie.github.io/semantic_sugar/)**

![Puzzle 8 after eleven guesses: piano is frozen solid, tea is lukewarm, butter is scorching, and sugar and bee are on fire](docs/board.png)

## How to play

Type any word. The game ranks it against 50,569 words by how close its **meaning** is to the secret word. Spelling doesn't matter. Rank 1 is the answer.

In puzzle 8, the secret word is *honey*:

| Guess | Rank | Temperature |
| --- | --- | --- |
| piano | 34,054 | frozen solid |
| garden | 7,130 | cold |
| tea | 253 | lukewarm |
| butter | 21 | scorching |
| bee | 4 | on fire |

- **Play as much as you like.** Step through the puzzles or open a random one you haven't played.
- **Stuck?** A hint gives you a word about halfway between your best guess and the answer. It counts as a guess.
- **Finished?** See the 250 closest words and how many of them you found.
- **Play together.** *Copy link* sends someone the same puzzle.
- **Come back later.** Your games are saved in your browser. There is no account.

## How it works

Each word has a list of 300 numbers that describes its meaning, from [ConceptNet Numberbatch](https://github.com/commonsense/conceptnet-numberbatch). Words with similar meanings have similar numbers, so closeness can be calculated.

1. **Clean the word list.** `audit_vocab.py` takes out names, most inflected forms, stop words and anything not in the dictionary. Offensive words can be guessed, but are never an answer or a hint.
2. **Spread the scores.** The average of all words is subtracted first. Otherwise every word looks a little like every other one.
3. **Rank everything in advance.** `build_static.py` picks 500 common words as answers and ranks the whole list for each one.
4. **Play without a server.** The page loads one file of about 200 kB per puzzle and does the rest in your browser.

The rank sets the temperature, not the raw score, so "hot" means the same in every puzzle.

## Run it yourself

Needs Python 3.12.

```sh
pip install -r requirements.txt
curl -fLO https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/numberbatch-en-19.08.txt.gz
python build_static.py --count 500     # builds the game into site/
python -m http.server 8001 --directory site
```

Then open http://127.0.0.1:8001.

**Make your own puzzles:** put one word per line in a file and run `python build_static.py --secrets my_words.txt`. To change which words can be guessed, edit `vocab_keep.txt` and `vocab_drop.txt`, then run `python audit_vocab.py`.

**Play in the terminal:** `python numberbatch_demo.py`. Add `--neighbors cold` to see the words closest to *cold*.

| File | What it does |
| --- | --- |
| `static_page.html` | the game page |
| `build_static.py` | ranks the words and builds the site |
| `vocab_kept.csv` | the finished word list |
| `audit_vocab.py` | makes that list and reports what it removed |
| `numberbatch_demo.py` | loads the word vectors; also the terminal version |
| `server.py`, `index.html` | an earlier version, *Warmer*, that runs on a server |

Every push to `main` builds and publishes the site with GitHub Actions.

**Saved games** belong to one version of the words, answers and temperature bands, `a83cd6ba`. The build stops if that version changes, so an update can't drop anyone's games by accident. To change the words on purpose, put the new version after `--expect` in `.github/workflows/deploy.yml`; saved games then start over.

## Credits

Inspired by [Cemantle](https://cemantle.certitudes.org/), then rebuilt from the ground up with new scoring, a new design and no daily limit.

This game contains data made from [ConceptNet Numberbatch](https://github.com/commonsense/conceptnet-numberbatch), by Luminoso Technologies, Inc., used under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The rankings made from it are available under the same license. Paper: Robyn Speer, Joshua Chin and Catherine Havasi (2017), "ConceptNet 5.5: An Open Multilingual Graph of General Knowledge", AAAI 2017.

Word frequencies: [wordfreq](https://github.com/rspeer/wordfreq). Dictionary: WordNet, through [NLTK](https://www.nltk.org/).
