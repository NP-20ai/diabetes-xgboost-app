# Use an official Node.js runtime as a parent image
FROM node:16

# Set the working directory inside the container
WORKDIR /app

# Copy package.json and package-lock.json (if present)
COPY package*.json ./

# Install dependencies
RUN npm install


# Add Python for XGBoost
RUN apt-get update && \
    apt-get install -y python3 python3-pip && \
    pip3 install --no-cache-dir numpy pandas scikit-learn xgboost
    
# Copy the rest of the backend application code
COPY . .

# Expose the backend API on port 5000
EXPOSE 5000

# Run the backend server (replace server.js with your entry point if necessary)
CMD ["node", "server.js"]
