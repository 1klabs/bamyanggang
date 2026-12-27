# Accuracy and safety

This may be out of date. The source comes first: read it before relying on a name or a number here.

- Never trade accuracy for speed without saying so.
- Compare every output slice with the fp32 reference, not only the total. A better total can hide a worse `action`:

  ```sh
  python3 tools/check_accuracy.py --graph-json MODEL/graph.json --ref ref.bin --base before.npy --cand after.npy
  ```

- Use 140 frames or more. The model remembers 128, and mistakes can show up only after that.
- Check the whole output for NaN and infinity, `hidden_state` too, before it becomes history. If there is one, the session starts over.
- Frames of one drive run in order. A late frame of an earlier drive must never get into a new one.
- Requests come from the network. Check sizes and types before using them.
- The comma's software is updated separately. Don't change what existing requests mean. Announce new abilities in the model's metadata, and leave requests that don't use them as they were.
