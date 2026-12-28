_c = {"02": (493, 130, 192, 47), "03": (207, 68, 79, 37), "04": (497, 158, 315, 9), "05": (393, 156, 224, 47), "10": (260, 67, 97, 25), "11": (729, 173, 526, 78), "14": (332, 92, 117, 77), "15": (373, 176, 236, 41)}
_w = {"02": "The step lies 17 to 20 updates before the checkpoint, so the update is clear for a few texts only. No direction of the model's own words can be stated.",
      "03": "The step is the first after a checkpoint, 37 to 40 updates before the next, so no update can be told. No group of words can be given: Japanese words that seemed to be one are left over from the logged step 130.",
      "04": "Two copies of the same orange3 file (python3.7 and python3.8) cannot be told apart. Only 9 rows look written, no group can be given. In this run every trained response is a right one, so a direction would say nothing.",
      "05": "One response of the third update probably listed the running processes (names of the training cluster's own workers moved together); the exact command is open and therefore not named. No group of words can be given.",
      "10": "The largest search output (43 rows of a pillow tree in update 4) fits no command of the library well and is not named. No group of words can be given.",
      "11": "Three large searches through datalad, pillow and pandas trees are named only with reserve, because another search word would leave the same rows. Of the words written, only the Chinese ones have a direction that I would state.",
      "14": "The step is the last before a checkpoint; whatever was pushed weakly shows only among the rows of the next ten steps. Whether the words in foreign scripts were pushed up or down is not safe to say.",
      "15": "33 to 36 updates before the checkpoint no update can be told. A search for redirects in tornado fits most, but not all rows and is not named. No group of words can be given."}
DARK = {k: f"{a} rows were clearly pushed in this step; {b} of them lie in texts named with 0.8 or more, {c} in all named texts, the rest in nothing I can name. Open: the prompts, the responses and their scores, and the exact searches; {d} rows look written by the model itself, most cannot be tied to one response. {_w[k]}" for k, (a, b, c, d) in _c.items()}
SENTENCE = {
 "02": "In step 186 the model very probably read numpy's polynomial base class, datalad's dialog, log and BIDS code, and pillow's PDF parser together with its test file.",
 "03": "In step 141 the model very probably had pillow's table of EXIF tags, a pandas test about a multi-level index and pandas' sorting code in view.",
 "04": "In step 5 the model worked on orange3's table of predictions (widget, test and drawing code), on pillow's reader for BLP images and on scrapy's redirect test.",
 "05": "In step 49 the first update learned from coverage's template engine and its test, the last one from three datalad files that belong together: config.py, nonasyncrunner.py and cmd_protocols.py.",
 "10": "In step 100 the model read C sources of numpy (umathmodule.c, sequence.c), the sparse and algorithm code of pandas and scrapy's XML iterator, and the weights show in which of the four updates each was used.",
 "11": "In step 79 one response slid into Chinese and was rewarded above the average of its prompt, while others read datalad's config.py, orange3's scoring.py and pillow's ImageDraw.py, each with its test file.",
 "14": "In step 30 one task was about HTTP headers in foreign scripts: the model read aiohttp's test file with a Russian header and probably wrote a test of its own in Hindi, Hebrew, Spanish, Chinese and Russian.",
 "15": "In step 72 the model read orange3's scatter plot and column selection, the URL library yarl, tornado's HTTP client test and pillow's C code for resampling images."}
