PY=python
DATA=data/sample_reviews.csv

setup:
	$(PY) -m pip install -r requirements.txt

train:
	$(PY) -m src.train --data $(DATA)

evaluate:
	$(PY) -m src.evaluate --data $(DATA)

predict:
	$(PY) -m src.predict --text "Great quality!"

clean:
	rm -rf models/* reports/metrics.json reports/figures/*.png
