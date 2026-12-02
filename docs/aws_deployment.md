# Deploying to AWS EC2

The app runs on one EC2 server with Docker Compose: the **FastAPI** scoring API on port `8000` and the **Streamlit** dashboard on port `8501`.

```
Browser ──► EC2 :8501  Streamlit dashboard ──► EC2 :8000  FastAPI ──► fraud_pipeline.joblib
```

**Cost:** a `t3.small` costs roughly $0.02/hour. A free-tier `t3.micro` also works because the setup script adds swap memory. **Stop the instance when you're not demoing it.**

---

## Step 1: Push the project to GitHub

The server downloads the code from GitHub, so push first:

```bash
git remote add origin https://github.com/Ugoddy/Credit-Card-Fraud-Detection.git
git push -u origin main
```

If your repo name is different, change `REPO_URL` at the top of `aws/ec2_user_data.sh`.

## Step 2: Launch the server

AWS Console → **EC2** → **Launch instance**

| Setting | Value |
|---|---|
| Name | `fraud-detection-app` |
| AMI | **Ubuntu Server 24.04 LTS** |
| Instance type | `t3.small` (or `t3.micro` for free tier) |
| Key pair | create a new one and download the `.pem` file (keep it safe) |
| Network settings → Edit → Security group rules | **SSH 22** from *My IP* · **Custom TCP 8501** from *Anywhere* · **Custom TCP 8000** from *Anywhere* |
| Storage | 16 GB gp3 |
| Advanced details → **User data** | paste the whole of `aws/ec2_user_data.sh` |

Click **Launch instance**. The user-data script installs Docker, clones the repo and runs `docker compose up --build -d` automatically. This takes about 4–6 minutes.

## Step 3: Open the app

Copy the instance's **Public IPv4 address** and open:

- Dashboard: `http://<PUBLIC-IP>:8501`
- API docs: `http://<PUBLIC-IP>:8000/docs`

If the page doesn't load yet, check the setup progress:

```bash
ssh -i fraud-key.pem ubuntu@<PUBLIC-IP>
sudo tail -f /var/log/cloud-init-output.log     # wait for the compose output
docker ps                                       # you should see fraud-api and fraud-dashboard
```

## Step 4 (optional): one-click redeploys from GitHub

`.github/workflows/deploy-ec2.yml` logs in to the server, pulls the latest code and rebuilds the containers.

1. GitHub repo → **Settings → Secrets and variables → Actions → New repository secret**, then add:
   - `EC2_HOST`: the public IP
   - `EC2_USER`: `ubuntu`
   - `EC2_SSH_KEY`: the full text of your `.pem` file
2. **Actions** tab → **Deploy to AWS EC2** → **Run workflow**

## Step 5 (optional): store the model in S3

Model files are small enough to keep in git. To follow the more "production" pattern of storing models in S3:

```bash
aws s3 mb s3://<your-bucket>
MODEL_BUCKET=s3://<your-bucket>/fraud-detection ./aws/sync_model_s3.sh upload     # after training
MODEL_BUCKET=s3://<your-bucket>/fraud-detection ./aws/sync_model_s3.sh download   # on the server
```

On the server, attach an IAM role with `AmazonS3ReadOnlyAccess` so it can read the bucket without access keys.

## Clean up

EC2 → select the instance → **Instance state → Stop** (keeps it for later) or **Terminate** (deletes it).

## Troubleshooting

| Problem | Fix |
|---|---|
| Page times out | The security group is missing port 8501/8000, or setup is still running |
| `permission denied` running docker | Log out and back in (the `ubuntu` user was added to the docker group), or use `sudo docker …` |
| Build killed / out of memory | Use `t3.small`, or check that swap exists with `free -h` |
| Dashboard shows "Scoring failed" | The API container is down. Run `docker compose logs api` |
