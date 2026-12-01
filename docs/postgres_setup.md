# Installing PostgreSQL 16 in Ubuntu on WSL

For: anyone on the team using Windows with Ubuntu 24.04 on WSL (the setup this project was built on). Teammates on macOS or native Linux: see the last section.

You need about 15 minutes, `sudo` rights, and about 3 GB of free disk space (the loaded database is about 2.2 GB).

## 1. Check whether PostgreSQL is already installed

```bash
psql --version
```

If this prints `psql (PostgreSQL) 16.x`, skip to step 3. If it says `command not found`, continue.

## 2. Install

```bash
sudo apt update
sudo apt install -y postgresql
```

Ubuntu 24.04 installs PostgreSQL 16. Everyone on the team should use version 16, so the migration files behave the same everywhere.

## 3. Start the server, and keep it starting automatically

```bash
sudo systemctl enable --now postgresql
systemctl status postgresql --no-pager      # should say "active"
```

If `systemctl` says *"System has not been booted with systemd"*, your WSL has systemd turned off. Use `sudo service postgresql start` instead, and run it again after every restart of WSL.

Check that it answers:

```bash
sudo -u postgres psql -c "SELECT version();"
```

## 4. Create the project's user and database

PostgreSQL starts with one administrator account, `postgres`. Create a separate account for the project, called `jobrec`, which owns a database also called `jobrec`:

```bash
sudo -u postgres createuser --pwprompt jobrec     # type a password twice; remember it
sudo -u postgres createdb --owner=jobrec jobrec
```

Choose a password made of letters and digits only. Symbols such as `@`, `:` or `/` would need special encoding in the next step.

## 5. Tell the project how to connect

In the project folder, copy the template and put your password in it:

```bash
cd /mnt/d/job_recommender_system        # your project folder
cp .env.example .env                    # skip if .env exists; then add the line below to it
nano .env
```

`.env` must contain this line, with your password:

```
DATABASE_URL=postgresql://jobrec:YOUR_PASSWORD@localhost:5432/jobrec
```

`.env` is personal and is never committed. Each teammate has their own.

Test the connection:

```bash
psql "postgresql://jobrec:YOUR_PASSWORD@localhost:5432/jobrec" -c "\conninfo"
```

It should say *You are connected to database "jobrec" as user "jobrec" on host "localhost"*.

## 6. Build the project database

```bash
. .venv/bin/activate                    # or create it: python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m db.manage migrate             # creates the tables
python -m db.manage load                # loads the data, about 4 minutes
python -m db.manage check               # every line should start with OK
```

`load` needs the preprocessed data files. If you didn't run the pipeline yourself, get `db_inputs.zip` from the team and unzip it in the project folder first (see `docs/database.md`).

## 7. Optional: a graphical tool

WSL forwards `localhost`, so Windows programs can reach the database directly. Install [DBeaver](https://dbeaver.io/) or [pgAdmin](https://www.pgadmin.org/) on Windows and connect with: host `localhost`, port `5432`, database `jobrec`, user `jobrec`, and your password.

## Troubleshooting

| Message | Cause and fix |
|---|---|
| `connection refused` / `Is the server running` | The server isn't running, usually after WSL restarted. Run `sudo systemctl start postgresql` (or `sudo service postgresql start`) |
| `password authentication failed for user "jobrec"` | Wrong password in `.env`. Reset it: `sudo -u postgres psql -c "ALTER USER jobrec PASSWORD 'newpassword';"` |
| `Peer authentication failed` | You ran `psql -U jobrec` without a host. Use the full `postgresql://...@localhost/...` address, which logs in with the password |
| `database "jobrec" does not exist` | Step 4 was skipped: run the `createdb` line |
| `permission denied for schema public` | The database isn't owned by `jobrec`: `sudo -u postgres psql -c "ALTER DATABASE jobrec OWNER TO jobrec;"` |
| `DATABASE_URL is not set` | `.env` is missing the `DATABASE_URL=` line, or you aren't in the project folder |
| `Run python -m db.manage migrate first` | A new migration arrived with `git pull`; run `migrate` |

## Teammates not on WSL

- **macOS:** install [Postgres.app](https://postgresapp.com/) (choose version 16), or run `brew install postgresql@16 && brew services start postgresql@16`. Then from step 4, run the commands without `sudo -u postgres`.
- **Native Ubuntu/Debian:** same steps as above.
- **Windows without WSL:** use the PostgreSQL 16 installer from postgresql.org, then run steps 4–6 in its "SQL Shell" and a normal terminal.

Steps 5 and 6 are the same everywhere.
