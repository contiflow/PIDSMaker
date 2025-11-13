# Use a fixed Ubuntu version for stability
FROM ubuntu:22.04

# Set noninteractive frontend and timezone
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# -------------------------------
# Install system dependencies
# -------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    ca-certificates \
    graphviz \
    gnupg \
    lsb-release \
    maven \
    openjdk-8-jdk \
    sudo \
    git \
    curl \
    bzip2 \
    && rm -rf /var/lib/apt/lists/*

# Set JAVA environment variables
ENV JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64
ENV PATH=$JAVA_HOME/bin:$PATH

# -------------------------------
# Install Anaconda (Python 3.9 environment)
# -------------------------------
ENV CONDA_DIR=/opt/conda
RUN wget --quiet https://repo.anaconda.com/archive/Anaconda3-2023.03-1-Linux-x86_64.sh -O /tmp/anaconda.sh \
    && bash /tmp/anaconda.sh -b -p $CONDA_DIR \
    && rm /tmp/anaconda.sh
ENV PATH="$CONDA_DIR/bin:$PATH"

# -------------------------------
# Create a non-root user
# -------------------------------
ARG USER_ID=1000
ARG GROUP_ID=1000
ARG USER_NAME=pids
RUN groupadd -g ${GROUP_ID} ${USER_NAME} \
    && useradd -m -u ${USER_ID} -g ${GROUP_ID} -s /bin/bash ${USER_NAME}

WORKDIR /home/${USER_NAME}

# -------------------------------
# Create Python environment and install dependencies
# -------------------------------
# Use conda to create environment
RUN conda create -n pids python=3.9 -y \
    && echo "source $CONDA_DIR/etc/profile.d/conda.sh" >> /home/${USER_NAME}/.bashrc \
    && echo "conda activate pids" >> /home/${USER_NAME}/.bashrc

# Switch shell to use conda environment
SHELL ["conda", "run", "-n", "pids", "/bin/bash", "-c"]

# Install Python packages via conda/pip
RUN conda install -y psycopg2 tqdm \
    && pip install --no-cache-dir \
        scikit-learn==1.2.0 \
        networkx==2.8.7 \
        xxhash==3.2.0 \
        graphviz==0.20.1 \
        psutil \
        scipy==1.10.1 \
        matplotlib==3.8.4 \
        wandb==0.16.6 \
        chardet==5.2.0 \
        nltk==3.8.1 \
        igraph==0.11.5 \
        cairocffi==1.7.0 \
        wget==3.2 \
        gensim==4.3.1 \
        pytz==2024.1 \
        pandas==2.2.2 \
        yacs==0.1.8

# Install PyTorch + CUDA
RUN conda install -y pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia

# Install PyG and related packages
RUN pip install --no-cache-dir \
        torch_geometric==2.5.3 \
        pyg_lib==0.2.0 \
        torch_scatter==2.1.1 \
        torch_sparse==0.6.17 \
        torch_cluster==1.6.1 \
        torch_spline_conv==1.2.2 \
        -f https://data.pyg.org/whl/torch-1.13.0+cu117.html

# Additional Python packages
RUN pip install --no-cache-dir \
        gdown==5.2.0 \
        pytest==8.3.5 pytest-cov==6.1.1 \
        pre-commit==4.2.0 \
        setuptools==61.0 \
        mkdocs-material==9.6.12 mkdocs-glightbox==0.4.0

# -------------------------------
# Copy project files and set permissions
# -------------------------------
COPY . /home/${USER_NAME}/
RUN chown -R ${USER_NAME}:${USER_NAME} /home/${USER_NAME}

# Switch to non-root user
USER ${USER_NAME}
WORKDIR /home/${USER_NAME}

# -------------------------------
# Install local package if available
# -------------------------------
RUN if [ -f pyproject.toml ]; then pip install -e .; else echo "No pyproject.toml found, skipping install"; fi
RUN if [ -f .pre-commit-config.yaml ]; then pre-commit install; else echo "No pre-commit config found, skipping"; fi

# Set default shell back to bash
SHELL ["/bin/bash", "-c"]
