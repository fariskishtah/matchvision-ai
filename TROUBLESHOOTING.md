# Troubleshooting

- A startup error names the missing binary or checkpoint. Check `data/product/run/api.log` and `data/product/run/worker.log` for process and inference failures.
- Keep port 8765 clear and use one worker. The native and Compose modes use the same port. Stop one before starting the other.
- If a job fails, inspect its error in the match. Retry reuses its saved settings. Interrupted runs can restart from the beginning.
- If possession is unknown, inspect the source frame and its player and ball evidence. Review confidently identifiable intervals from Studio. For pitch calibration, use measured geometry and visible landmarks; an incorrect fifth point rejects the fit.
- For low storage, move unrelated files yourself or reserve space before installing or processing more video. The project keeps previous analyses and review exports.
