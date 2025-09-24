# Set up
1. Create python environment and install `torch`, `torchaudio`, `transformers`. You can do this through conda or venv, either way you should change .sh to activate the correct one, previous repos have instructions on how to create an environment.
2. From the `yt-downloader-unity-sender` repository, you must have created a scratch space to store files. Create a sub-folder in the scratch space to store the detected languages. So you should have `your-space/wavs/` and `your-space/lang_ids`. Refer to note below to get a refresher of how to create a scratch space. Change the wav and lang_ids path defined in `detect_language.py`.
3. The resources configured in `scron_detect.sh` and `run_detect.sh` should be enough, just adjust python environment activation if necessary.

Note: On Unity you should create a scratch space, which can store very large collections up to terabytes. Connect to Unity cluster, and read this document. You can run ws_allocate -m yourusername@umass.edu -r 3 yt-lang-detect 30. This will give you a 30 days space, that you can extend 5 times, so your space will actually 6 months if you don't forget to extend it! You can extend by ws_extend yt-lang-detect 30. You can also create a space that the whole PI group can access, or share with individual users with ws_share share yt-lang-detect username2_umass_edu. Use ws_list -v to view your spaces. After you create your scratch space note down the path. We will refer to this path as SCRATCH_PATH.

# Understanding the pipeline
On the Angwin server there are two programs, one for downloading and scraping youtube, one for watching new downloaded wav files and sending them to Unity.

On the Unity server there is a cron job running every 7 hours, it looks at the `wav` directory and detects language as much as it can in 7 hours. The detection logic and sbatch script is in this directory. Including the crontab logic.

The `run_detect.sh` can be used outside scrontab, submitted as `sbatch run_detect.sh`, which can be used to test the code or do detection outside cron schedule, it is meant for you to debug any problems.

# Setting up crontab
Run `crontab cron_file` to add the cron logic, this will be set to run at hours divisible by 7.
Confirm with `crontab -l`, make sure the command listed is correct.

These steps should complete the Unity language detection pipeline.

The detected languages will be in the paths defined in `detect_language.py`.